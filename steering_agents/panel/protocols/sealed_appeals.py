"""Protocol 10: The Sealed Verdict and Appeals Court (`sealed_appeals`).

Locks in a Round 1 provisional verdict `V_0` using the grouped revealed Round 0 format, seals it (stripping vote
counts and Round 1 transcript), and submits it to a structured appeals court:
  - R1 (`r1`, `r1_tie`): Grouped revealed R0 vote -> seal `V_0` (1 fresh `r1_judge` call only if tied).
  - R2 (`appeal`): 4 fresh appellants inspect `V_0` along 4 distinct failure angles (appeal or uphold).
  - R3 (`defense`): Only filed appeals go to a rotated fresh defender evaluating whether `V_0` withstands the appeal.
  - R4 (`select`): 4 fresh reviewers read all filed appeals + defenses and vote to advance one replacement or uphold.
  - R5 (``): If a replacement `R*` strictly beats uphold, 4 fresh reviewers judge `V_0` vs `R*` in swapped order.
`decide()` overturns `V_0` ONLY if >= ceil(0.75 * N) (3 of 4 for N=4) Round 5 reviewers choose `R*`.

See docs/communication_protocols.md (Protocol 10) for the full specification.
"""
from __future__ import annotations

import copy
import math
from collections import Counter
from typing import Any

from ...mas import Call, sys_user
from .base import Protocol, RoundCtx, unique_candidates
from .builtins import DebateProtocol
from .helpers import (
    dedup_rationales,
    norm_label,
    option_text,
    parse_label_in,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
    short_text,
)
from .registry import register

_APPEAL_ANGLES: tuple[tuple[str, str, str], ...] = (
    (
        "neglected_alternative",
        "Better neglected alternative",
        "Check whether another answer option (including any overlooked differential or earlier runner-up) "
        "fits the entire patient case strictly better than the provisional verdict.",
    ),
    (
        "false_fact",
        "False medical fact or mechanism",
        "Check whether the provisional verdict relies on an incorrect medical fact, pathophysiology, "
        "drug mechanism, diagnostic criterion, or clinical guideline.",
    ),
    (
        "wrong_step",
        "Wrong clinical question or management step",
        "Check whether the provisional verdict answers the wrong clinical question or chooses the wrong step "
        "in the diagnostic or management sequence.",
    ),
    (
        "overlooked_exception",
        "Overlooked exception, contraindication, or pertinent negative",
        "Check whether an exception, contraindication, age/pregnancy/comorbidity modifier, cutoff, "
        "or pertinent negative in the case rules out the provisional verdict.",
    ),
)

_R1_TIE_SYSTEM = (
    "You are an impartial clinical tie-break judge selecting one provisional verdict among tied candidate answers. "
    "Choose strictly on clinical accuracy and fit with the case."
)

_APPEAL_SYSTEM = (
    "You are an independent appeals reviewer examining a sealed provisional medical verdict. "
    "You have NOT been told how many people supported it. Be conservative and honest: file an appeal ONLY if "
    "you find concrete, defensible grounds for a specific replacement option; otherwise uphold."
)

_DEFENSE_SYSTEM = (
    "You are an independent clinical defender testing whether a sealed provisional verdict withstands a filed appeal. "
    "Evaluate the appeal strictly on the case facts and established medicine."
)

_SELECT_SYSTEM = (
    "You are an independent appeals panelist reviewing all filed appeals and their defenses against a provisional verdict. "
    "Advance a replacement ONLY if it has a stronger case than upholding the provisional verdict."
)

_R5_SYSTEM = (
    "You are an independent final appeals judge deciding between two candidate answers using the case, "
    "independent rationales, and the appellate record. Ignore presentation order."
)


def _to_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
    return None


@register("sealed_appeals")
class SealedAppealsProtocol(Protocol):
    """Seal R1 revealed verdict; 4 targeted appeals; defense; select; 3-of-4 supermajority to overturn."""

    default_orchestrator_policy = "never"

    def __init__(self, proto_id: str, params: dict[str, Any] | None = None):
        super().__init__(proto_id, params)
        self.params["orchestrator_policy"] = "never"

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        n = int((cfg.get("agents") or {}).get("n", 0))
        if n < 2:
            raise ValueError(f"protocol {self.id}: requires agents.n >= 2, got {n}")

    def n_rounds(self, cfg: dict) -> int:
        return 5

    def requires_think(self, cfg: dict) -> bool:
        return DebateProtocol(self.id, {}).requires_think(cfg)

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        return "never"

    def subphases(self, r: int, cfg: dict) -> list[str]:
        return {
            1: ["r1", "r1_tie"],
            2: ["appeal"],
            3: ["defense"],
            4: ["select"],
            5: [""],
        }.get(r, [])

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        r0_pool = unique_candidates(r0)
        return {
            "r1_votes": {},
            "r1_tied": [],
            "provisional": None,
            "provisional_source": None,
            "appeal_responses": {},
            "appeals": [],
            "defenses": [],
            "select_votes": {},
            "winning_replacement": None,
            "r5_order": {},
            "r5_votes": {},
            "failed": (len(r0_pool) == 0),
            "fail_reason": "no_r0_candidates" if len(r0_pool) == 0 else None,
        }

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        t = r + 1
        phase = f"rev:{self.id}:{subphase}" if subphase else f"rev:{self.id}"
        st = ctx.state
        if st.get("failed"):
            return []

        if r == 1 and subphase == "r1":
            deb_calls = DebateProtocol(self.id, {}).calls(ctx, 1, "")
            return [
                Call(
                    ctx.run_id, t, phase, c.agent, c.messages,
                    info={**(c.info or {}), "round": r, "protocol": self.id, "subphase": subphase},
                )
                for c in deb_calls
            ]

        if r == 1 and subphase == "r1_tie":
            if st.get("provisional") is not None:
                return []
            tied = list(st.get("r1_tied") or [])
            if len(tied) < 2:
                return []
            r1_votes = st.get("r1_votes") or {}
            lines = []
            for opt in tied:
                rats = [
                    short_text(v.get("rationale", ""), 260)
                    for v in r1_votes.values()
                    if isinstance(v, dict) and not v.get("failed") and v.get("label") == opt and v.get("rationale")
                ]
                rat_str = "; ".join(rats[:2]) if rats else "(no rationale provided)"
                lines.append(f"  {option_text(ctx, opt)} — rationale: {rat_str}")
            lines_text = "\n".join(lines)
            user = (
                f"{ctx.task}\n\n"
                "The initial panel is tied between the following candidates:\n"
                f"{lines_text}\n\n"
                "Select the single best candidate based strictly on the case facts.\n\n"
                f"{restricted_answer_fmt(ctx.spec, tied)}"
            )
            return [Call(
                ctx.run_id, t, phase, "r1_judge",
                sys_user(_R1_TIE_SYSTEM, user),
                info={
                    "round": r,
                    "protocol": self.id,
                    "subphase": subphase,
                    "tied": tied,
                    "model_slot": "base",
                },
            )]

        v0 = st.get("provisional")
        if not v0:
            return []

        if r == 2 and subphase == "appeal":
            pool = unique_candidates(ctx.r0)
            other_r0 = sorted(lab for lab in pool if lab != v0)
            labels = list(ctx.spec.get("labels") or [])
            allowed_note = f" (must be a valid label in {', '.join(labels)} other than {v0})" if labels else ""
            out = []
            for i, a in enumerate(ctx.agents):
                angle_key, angle_title, angle_desc = _APPEAL_ANGLES[i % len(_APPEAL_ANGLES)]
                extra = ""
                if angle_key == "neglected_alternative" and other_r0:
                    extra = (
                        "\n\nOther options previously mentioned in initial differentials "
                        f"(unordered, no counts): {', '.join(other_r0)}"
                    )
                user = (
                    f"{ctx.task}\n\n"
                    f"Sealed provisional verdict: {option_text(ctx, v0)}\n\n"
                    f"Your assigned appeal angle — {angle_title}:\n{angle_desc}{extra}\n\n"
                    "Decide whether to file an appeal proposing one specific replacement option "
                    f"or to uphold the provisional verdict{allowed_note}.\n\n"
                    'Reply with JSON only: {"action": "appeal|uphold", '
                    '"replacement": "<label or null>", "grounds": "<at most 80 words>"}'
                )
                out.append(Call(
                    ctx.run_id, t, phase, f"appeal_{a}",
                    sys_user(_APPEAL_SYSTEM, user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "subphase": subphase,
                        "angle": angle_key,
                        "angle_title": angle_title,
                        "appellant": a,
                        "appellant_idx": i,
                        "model_slot": "base",
                    },
                ))
            return out

        appeals = list(st.get("appeals") or [])
        if r == 3 and subphase == "defense":
            if not appeals:
                return []
            out = []
            for ap in appeals:
                def_idx = (int(ap["appellant_idx"]) + 1) % len(ctx.agents)
                defender = ctx.agents[def_idx]
                rep = ap["replacement"]
                user = (
                    f"{ctx.task}\n\n"
                    f"Sealed provisional verdict: {option_text(ctx, v0)}\n\n"
                    f"Filed appeal ({ap['appeal_id']} — {ap['angle_title']}):\n"
                    f"  Proposed replacement: {option_text(ctx, rep)}\n"
                    f"  Grounds: {ap['grounds'] or '(none stated)'}\n\n"
                    "Test whether the provisional verdict withstands this appeal based on the case facts "
                    "and medical knowledge. Point out where the appeal succeeds or fails.\n\n"
                    'Reply with JSON only: {"stands_against_appeal": true|false, '
                    '"rebuttal": "<at most 80 words>"}'
                )
                out.append(Call(
                    ctx.run_id, t, phase, f"defense_{ap['appeal_id'].lower()}",
                    sys_user(_DEFENSE_SYSTEM, user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "subphase": subphase,
                        "appeal_id": ap["appeal_id"],
                        "defender": defender,
                        "model_slot": "base",
                    },
                ))
            return out

        if r == 4 and subphase == "select":
            if not appeals:
                return []
            def_by_id = {d["appeal_id"]: d for d in (st.get("defenses") or [])}
            filed_reps = sorted({ap["replacement"] for ap in appeals})
            out = []
            for a in ctx.agents:
                ordered = list(appeals)
                seeded_rng(ctx.run_id, "select_order", a).shuffle(ordered)
                blocks = []
                for ap in ordered:
                    d = def_by_id.get(ap["appeal_id"]) or {}
                    stands = d.get("stands_against_appeal")
                    stands_txt = "yes" if stands is True else ("no" if stands is False else "unknown")
                    blocks.append(
                        f"[{ap['appeal_id']}] Angle: {ap['angle_title']}\n"
                        f"  Proposed replacement: {option_text(ctx, ap['replacement'])}\n"
                        f"  Appeal grounds: {ap['grounds'] or '(none)'}\n"
                        f"  Defense — verdict stands? {stands_txt}\n"
                        f"  Defense rebuttal: {d.get('rebuttal') or '(unavailable)'}"
                    )
                user = (
                    f"{ctx.task}\n\n"
                    f"Sealed provisional verdict: {option_text(ctx, v0)}\n\n"
                    "Filed appeals and defenses:\n\n"
                    + "\n\n".join(blocks)
                    + "\n\n"
                    "Decide whether to advance the single strongest proposed replacement "
                    f"({', '.join(filed_reps)}) to a final verdict comparison or to uphold the provisional verdict.\n\n"
                    'Reply with JSON only: {"action": "advance|uphold", '
                    f'"replacement": "<one of {", ".join(filed_reps)} or null>", '
                    '"reason": "<at most 50 words>"}'
                )
                out.append(Call(
                    ctx.run_id, t, phase, f"select_{a}",
                    sys_user(_SELECT_SYSTEM, user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "subphase": subphase,
                        "filed_reps": filed_reps,
                        "model_slot": "base",
                    },
                ))
            return out

        if r == 5 and subphase == "":
            r_star = st.get("winning_replacement")
            if not r_star:
                return []
            pool = unique_candidates(ctx.r0)
            def_by_id = {d["appeal_id"]: d for d in (st.get("defenses") or [])}
            winning_appeals = [ap for ap in appeals if ap.get("replacement") == r_star]
            appeal_blocks = []
            for ap in winning_appeals:
                d = def_by_id.get(ap["appeal_id"]) or {}
                stands = d.get("stands_against_appeal")
                stands_txt = "yes" if stands is True else ("no" if stands is False else "unknown")
                appeal_blocks.append(
                    f"[{ap['appeal_id']} — {ap['angle_title']}]\n"
                    f"  Appeal for {r_star}: {ap['grounds'] or '(none)'}\n"
                    f"  Defense for {v0} (stands? {stands_txt}): {d.get('rebuttal') or '(unavailable)'}"
                )
            r5_order = st.get("r5_order") or {}
            out = []
            for a in ctx.agents:
                order = list(r5_order.get(a) or [v0, r_star])
                opt_blocks = []
                for idx, opt in enumerate(order, 1):
                    role_tag = "provisional verdict" if opt == v0 else "challenged replacement"
                    rat = (
                        dedup_rationales(pool[opt], ctx.run_id, "r5", opt)
                        if opt in pool
                        else "(no initial rationale recorded)"
                    )
                    opt_blocks.append(
                        f"Option {idx}: {option_text(ctx, opt)} [{role_tag}]\n"
                        f"  Representative initial rationale: {rat}"
                    )
                user = (
                    f"{ctx.task}\n\n"
                    "Final appeals comparison between two candidates (no vote counts):\n\n"
                    + "\n\n".join(opt_blocks)
                    + "\n\nAppellate record:\n"
                    + ("\n\n".join(appeal_blocks) if appeal_blocks else "(none)")
                    + "\n\nChoose the better option strictly on clinical evidence and the case facts.\n\n"
                    f"{restricted_answer_fmt(ctx.spec, order)}"
                )
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_R5_SYSTEM, user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "options": order,
                        "model_slot": "base",
                    },
                ))
            return out

        return []

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        info = call.info or {}
        sub = info.get("subphase")
        if sub is None:
            sub = call.phase.split(":", 2)[2] if call.phase.count(":") >= 2 else ""
        labels = list(ctx.spec.get("labels") or [])
        v0 = ctx.state.get("provisional")

        if sub == "r1":
            return super().parse(call, text, ctx)

        if sub == "r1_tie":
            tied = info.get("tied") or ctx.state.get("r1_tied") or []
            return parse_label_in(text, ctx.spec, allowed=tied) if tied else super().parse(call, text, ctx)

        if sub == "appeal":
            obj = safe_json(text)
            if obj is None:
                return None
            action = str(obj.get("action") or "").strip().lower()
            if action not in ("appeal", "uphold"):
                return None
            grounds = short_text(obj.get("grounds", ""), 500)
            if action == "appeal":
                rep = norm_label(obj.get("replacement"), labels) if labels else obj.get("replacement")
                if not rep or rep == v0:
                    return None
                return {"action": "appeal", "replacement": rep, "grounds": grounds}
            return {"action": "uphold", "replacement": None, "grounds": grounds}

        if sub == "defense":
            obj = safe_json(text)
            if obj is None or "stands_against_appeal" not in obj:
                return None
            stands = _to_bool(obj.get("stands_against_appeal"))
            if stands is None:
                return None
            return {
                "stands_against_appeal": stands,
                "rebuttal": short_text(obj.get("rebuttal", ""), 500),
            }

        if sub == "select":
            obj = safe_json(text)
            if obj is None:
                return None
            action = str(obj.get("action") or "").strip().lower()
            if action not in ("advance", "uphold"):
                return None
            reason = short_text(obj.get("reason", ""), 400)
            if action == "advance":
                filed_reps = set(info.get("filed_reps") or [ap["replacement"] for ap in (ctx.state.get("appeals") or [])])
                rep = norm_label(obj.get("replacement"), labels) if labels else obj.get("replacement")
                if not rep or rep == v0 or (filed_reps and rep not in filed_reps):
                    return None
                return {"action": "advance", "replacement": rep, "reason": reason}
            return {"action": "uphold", "replacement": None, "reason": reason}

        if sub == "":
            r_star = ctx.state.get("winning_replacement")
            allowed = [x for x in (v0, r_star) if x]
            return parse_label_in(text, ctx.spec, allowed=allowed) if allowed else None

        return super().parse(call, text, ctx)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        st = copy.deepcopy(state)

        if r == 1 and subphase == "r1":
            valid: dict[str, dict] = {}
            for a in ctx.agents:
                res = results.get(a)
                if isinstance(res, dict) and not res.get("failed") and res.get("label") is not None:
                    valid[a] = res
            st["r1_votes"] = valid
            if valid:
                counts = Counter(v["label"] for v in valid.values()).most_common()
                top_n = counts[0][1]
                tied = sorted(lab for lab, n in counts if n == top_n)
                if len(tied) == 1:
                    st["provisional"] = tied[0]
                    st["provisional_source"] = "plurality"
                    st["r1_tied"] = []
                else:
                    st["provisional"] = None
                    st["provisional_source"] = None
                    st["r1_tied"] = tied
            else:
                st["failed"] = True
                st["fail_reason"] = "all_r1_failed"
                st["provisional"] = None
                st["provisional_source"] = None
                st["r1_tied"] = []
            return st

        if r == 1 and subphase == "r1_tie":
            if st.get("provisional") is not None or st.get("failed"):
                return st
            tied = list(st.get("r1_tied") or [])
            if not tied:
                st["failed"] = True
                return st
            judge = results.get("r1_judge")
            if isinstance(judge, dict) and not judge.get("failed") and judge.get("label") in set(tied):
                st["provisional"] = judge["label"]
                st["provisional_source"] = "r1_tie_judge"
            else:
                st["provisional"] = seeded_rng(ctx.run_id, "r1_tie_fallback").choice(tied)
                st["provisional_source"] = "r1_tie_fallback"
            return st

        v0 = st.get("provisional")
        if not v0 or st.get("failed"):
            return st

        if r == 2 and subphase == "appeal":
            appeal_responses: dict[str, dict] = {}
            appeals: list[dict] = []
            for i, a in enumerate(ctx.agents):
                angle_key, angle_title, _ = _APPEAL_ANGLES[i % len(_APPEAL_ANGLES)]
                res = results.get(f"appeal_{a}")
                if not isinstance(res, dict) or res.get("failed"):
                    continue
                appeal_responses[a] = res
                rep = res.get("replacement")
                if res.get("action") == "appeal" and rep and rep != v0:
                    appeals.append({
                        "appeal_id": f"AP{len(appeals) + 1}",
                        "appellant": a,
                        "appellant_idx": i,
                        "angle": angle_key,
                        "angle_title": angle_title,
                        "replacement": rep,
                        "grounds": short_text(res.get("grounds", ""), 500),
                    })
            st["appeal_responses"] = appeal_responses
            st["appeals"] = appeals
            return st

        if r == 3 and subphase == "defense":
            defenses: list[dict] = []
            for ap in st.get("appeals") or []:
                def_idx = (int(ap["appellant_idx"]) + 1) % len(ctx.agents)
                defender = ctx.agents[def_idx]
                res = results.get(f"defense_{ap['appeal_id'].lower()}")
                if isinstance(res, dict) and not res.get("failed"):
                    defenses.append({
                        "appeal_id": ap["appeal_id"],
                        "defender": defender,
                        "replacement": ap["replacement"],
                        "stands_against_appeal": bool(res.get("stands_against_appeal")),
                        "rebuttal": short_text(res.get("rebuttal", ""), 500),
                    })
                else:
                    defenses.append({
                        "appeal_id": ap["appeal_id"],
                        "defender": defender,
                        "replacement": ap["replacement"],
                        "stands_against_appeal": None,
                        "rebuttal": "",
                    })
            st["defenses"] = defenses
            return st

        if r == 4 and subphase == "select":
            select_votes: dict[str, dict] = {}
            uphold_count = 0
            rep_counts: Counter[str] = Counter()
            filed_reps = {ap["replacement"] for ap in (st.get("appeals") or []) if ap.get("replacement") != v0}
            for a in ctx.agents:
                res = results.get(f"select_{a}")
                if not isinstance(res, dict) or res.get("failed"):
                    continue
                select_votes[a] = res
                if res.get("action") == "advance" and res.get("replacement") in filed_reps:
                    rep_counts[res["replacement"]] += 1
                elif res.get("action") == "uphold":
                    uphold_count += 1
            st["select_votes"] = select_votes

            eligible = [rep for rep, cnt in rep_counts.items() if cnt > uphold_count]
            if eligible:
                rng = seeded_rng(ctx.run_id, "select_winner")
                jitter = {rep: rng.random() for rep in sorted(eligible)}
                r_star = max(eligible, key=lambda rep: (rep_counts[rep], jitter[rep]))
                st["winning_replacement"] = r_star
                agents_list = list(ctx.agents)
                seeded_rng(ctx.run_id, "r5_swap").shuffle(agents_list)
                half = len(agents_list) // 2
                st["r5_order"] = {
                    a: ([v0, r_star] if idx < half else [r_star, v0])
                    for idx, a in enumerate(agents_list)
                }
            else:
                st["winning_replacement"] = None
                st["r5_order"] = {}
            return st

        if r == 5 and subphase == "":
            r_star = st.get("winning_replacement")
            allowed = {x for x in (v0, r_star) if x}
            r5_votes: dict[str, dict] = {}
            for a in ctx.agents:
                res = results.get(a)
                if isinstance(res, dict) and not res.get("failed") and res.get("label") in allowed:
                    r5_votes[a] = res
            st["r5_votes"] = r5_votes
            return st

        return st

    def decide(self, state: dict, history: list[dict], orch: dict | None, ctx: RoundCtx) -> dict | None:
        v0 = state.get("provisional")
        r_star = state.get("winning_replacement")
        appeals_filed = len(state.get("appeals") or [])
        threshold = math.ceil(0.75 * len(ctx.agents))
        if state.get("failed") or not v0:
            return {
                "failed": True,
                "reason": state.get("fail_reason") or "no_provisional_verdict",
                "provisional": None,
                "winning_replacement": None,
                "overturned": False,
                "appeals_filed": appeals_filed,
                "r2_valid_responses": len(state.get("appeal_responses") or {}),
                "overturn_threshold": threshold,
            }
        r5_votes = state.get("r5_votes") or {}
        r_star_votes = (
            sum(1 for v in r5_votes.values() if isinstance(v, dict) and not v.get("failed") and v.get("label") == r_star)
            if r_star else 0
        )
        v0_votes = (
            sum(1 for v in r5_votes.values() if isinstance(v, dict) and not v.get("failed") and v.get("label") == v0)
            if r_star else 0
        )
        overturned = bool(r_star and r_star_votes >= threshold)
        return {
            "label": r_star if overturned else v0,
            "provisional": v0,
            "provisional_source": state.get("provisional_source"),
            "winning_replacement": r_star,
            "overturned": overturned,
            "appeals_filed": appeals_filed,
            "r2_valid_responses": len(state.get("appeal_responses") or {}),
            "r5_r_star_votes": r_star_votes,
            "r5_v0_votes": v0_votes,
            "overturn_threshold": threshold,
        }

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        if r == 1:
            return 200 + max(0, n_agents - 1) * 140 * max(1, k_r0)
        if r == 2:
            return 300
        if r == 3:
            return 350
        if r == 4:
            return 780
        return 620
