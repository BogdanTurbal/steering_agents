"""Protocol 1: The Courtroom (`courtroom`).

Role-locked defense lawyers argue every active candidate answer regardless of personal belief, cross-examine rival
cases, and close by admitting each case's single biggest weakness. Fresh jurors (running on base weights even in
thicket runs) read the anonymized trial record in per-juror shuffled candidate order and cast private votes.

See docs/communication_protocols.md (Protocol 1) for full specification.
"""
from __future__ import annotations

import copy

from ...mas import Call, sys_user
from .base import Protocol, RoundCtx, unique_candidates
from .helpers import (
    dedup_rationales,
    norm_label,
    option_text,
    parse_label_in,
    r0_rank_scores,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
    short_text,
)
from .registry import register

_VALID_ORCH_POLICIES = frozenset({"default", "always", "never", "on_tie"})

_NOMINATOR_SYS = (
    "You are an impartial medical case analyst. Your job is to identify the single strongest plausible alternative "
    "answer that could compete against the proposed option. Be clinically rigorous and concise."
)
_LAWYER_SYS = (
    "You are a role-locked medical advocate in a structured diagnostic courtroom. You must present the strongest "
    "honest clinical case for your assigned option(s) using evidence from the case stem, regardless of personal "
    "preference. Do not invent facts not in the case, and never mention votes, peer counts, or rankings."
)
_JUROR_SYS = (
    "You are an independent, impartial medical juror deciding a clinical multiple-choice question. You have no prior "
    "exposure to panel votes or deliberations. Evaluate the anonymized courtroom arguments strictly on clinical accuracy "
    "and evidence from the case stem."
)


def _trim_pool(
    pool_map: dict[str, dict],
    r0: dict[str, dict],
    run_id: str,
    max_candidates: int,
) -> list[str]:
    """Deterministically cap candidates at max_candidates while preserving at least one #2-only option if available."""
    labels = sorted(pool_map)
    if len(labels) <= max_candidates:
        selected = list(labels)
    else:
        rscores = r0_rank_scores(r0)
        rng = seeded_rng(run_id, "courtroom", "pool_trim")
        jitter = {lab: rng.random() for lab in labels}
        ranked = sorted(labels, key=lambda lab: (rscores.get(lab, 0), jitter[lab]), reverse=True)
        selected = ranked[:max_candidates]

        def _is_secondary_only(lab: str) -> bool:
            ranks = set(pool_map[lab].get("ranks") or [])
            return bool(ranks) and 1 not in ranks and any(r > 1 for r in ranks)

        if not any(_is_secondary_only(lab) for lab in selected):
            sec_candidates = [lab for lab in ranked[max_candidates:] if _is_secondary_only(lab)]
            if sec_candidates:
                selected[-1] = sec_candidates[0]

    # Shuffle deterministically so display order never leaks rank or support.
    order_rng = seeded_rng(run_id, "courtroom", "pool_order")
    order_rng.shuffle(selected)
    return selected


def _assign_lawyers(
    pool: list[str],
    r0: dict[str, dict],
    agents: tuple[str, ...],
    run_id: str,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Assign each candidate option to a lawyer, preferring options NOT matching each agent's R0 first choice."""
    own_first = {
        a: (r0.get(a) or {}).get("label")
        for a in agents
    }
    assignments: dict[str, list[str]] = {a: [] for a in agents}
    lawyer_of: dict[str, str] = {}

    if not pool or not agents:
        return assignments, lawyer_of

    rng = seeded_rng(run_id, "courtroom", "assign")
    opt_order = list(pool)
    rng.shuffle(opt_order)

    for opt in opt_order:
        # Prefer fewest assigned options so far, then NOT equal to agent's R0 first choice, then deterministic jitter.
        candidates = list(agents)
        jitter = {a: rng.random() for a in candidates}
        chosen = min(
            candidates,
            key=lambda a: (
                len(assignments[a]),
                1 if own_first.get(a) == opt else 0,
                jitter[a],
            ),
        )
        assignments[chosen].append(opt)
        lawyer_of[opt] = chosen

    return assignments, lawyer_of


def _jury_order(run_id: str, agent: str, pool: list[str]) -> list[str]:
    """Per-juror deterministic permutation of candidate options."""
    order = list(pool)
    seeded_rng(run_id, "jury", agent).shuffle(order)
    return order


@register("courtroom")
class CourtroomProtocol(Protocol):
    """Role-locked adversarial courtroom with fresh order-shuffled jurors."""

    default_orchestrator_policy = "on_tie"

    def _max_candidates(self) -> int | None:
        v = self.params.get("max_candidates")
        return None if v is None else int(v)

    def _strict_pool(self) -> bool:
        v = self.params.get("strict_pool", False)
        if not isinstance(v, bool):
            raise ValueError(f"protocol {self.id}: strict_pool must be a bool, got {v!r}")
        return v

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        if "rounds" in self.params and int(self.params["rounds"]) != 4:
            raise ValueError(f"protocol {self.id}: courtroom requires rounds=4")
        n = int((cfg.get("agents") or {}).get("n", 0))
        if n < 2:
            raise ValueError(f"protocol {self.id}: requires agents.n >= 2, got {n}")
        mc = self._max_candidates()
        if mc is not None and mc < 2:
            raise ValueError(f"protocol {self.id}: max_candidates must be >= 2, got {mc}")
        self._strict_pool()
        pol = str(self.params.get("orchestrator_policy", self.default_orchestrator_policy))
        if pol not in _VALID_ORCH_POLICIES:
            raise ValueError(f"protocol {self.id}: invalid orchestrator_policy {pol!r}")

    def n_rounds(self, cfg: dict) -> int:
        return 4

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        return str(self.params.get("orchestrator_policy", "on_tie"))

    def subphases(self, r: int, cfg: dict) -> list[str]:
        if r == 1:
            return ["nominate", "opening"]
        if r == 2:
            return ["crossexam"]
        if r == 3:
            return ["closing"]
        if r == 4:
            return [""]
        return []

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        agents = tuple(f"a{i + 1}" for i in range(int((cfg.get("agents") or {}).get("n", 4))))
        pool_map = unique_candidates(r0)
        k = len(pool_map)
        if k == 0:
            return {
                "k_r0": 0,
                "pool": [],
                "needs_nomination": False,
                "nomination": None,
                "r0_seeds": {},
                "assignments": {a: [] for a in agents},
                "lawyer_of": {},
                "openings": {},
                "attacks": [],
                "closings": {},
            }
        if k == 1:
            only = next(iter(pool_map))
            seed_note = dedup_rationales(pool_map[only], run_id, "courtroom", neutralize=True, ignore_rank=True)
            return {
                "k_r0": 1,
                "original_pool": [only],
                "dropped_candidates": [],
                "pool": [only],
                "needs_nomination": True,
                "nomination": None,
                "r0_seeds": {only: seed_note},
                "assignments": {a: [] for a in agents},
                "lawyer_of": {},
                "openings": {},
                "attacks": [],
                "closings": {},
            }

        orig_sorted = sorted(pool_map)
        mc = self._max_candidates()
        if mc is None:
            selected = list(orig_sorted)
            seeded_rng(run_id, "courtroom", "pool_order").shuffle(selected)
        else:
            selected = _trim_pool(pool_map, r0, run_id, mc)
        dropped = [lab for lab in orig_sorted if lab not in set(selected)]
        r0_seeds = {lab: dedup_rationales(pool_map[lab], run_id, "courtroom", neutralize=True, ignore_rank=True) for lab in selected}
        assignments, lawyer_of = _assign_lawyers(selected, r0, agents, run_id)
        return {
            "k_r0": k,
            "original_pool": orig_sorted,
            "dropped_candidates": dropped,
            "pool": selected,
            "needs_nomination": False,
            "nomination": None,
            "r0_seeds": r0_seeds,
            "assignments": assignments,
            "lawyer_of": lawyer_of,
            "openings": {},
            "attacks": [],
            "closings": {},
        }

    def _format_case_list(self, ctx: RoundCtx, order: list[str], openings: dict[str, str]) -> str:
        blocks = []
        for idx, opt in enumerate(order, 1):
            stmt = openings.get(opt) or ctx.state.get("r0_seeds", {}).get(opt) or "(no opening statement submitted)"
            blocks.append(f"Case {idx} — {option_text(ctx, opt)}:\n  Opening: {stmt}")
        return "\n\n".join(blocks)

    def _format_trial_record(
        self,
        ctx: RoundCtx,
        order: list[str],
        state: dict,
        *,
        include_attacks: bool = True,
    ) -> str:
        openings = state.get("openings") or {}
        attacks = state.get("attacks") or []
        closings = state.get("closings") or {}
        seeds = state.get("r0_seeds") or {}

        attacks_by_target: dict[str, list[str]] = {opt: [] for opt in order}
        for atk in attacks:
            tgt = atk.get("target")
            txt = atk.get("attack")
            if tgt in attacks_by_target and txt:
                attacks_by_target[tgt].append(txt)

        blocks = []
        for idx, opt in enumerate(order, 1):
            lines = [f"Case {idx} — {option_text(ctx, opt)}:"]
            opening = openings.get(opt) or "(no opening statement submitted)"
            lines.append(f"  Opening statement: {opening}")
            if include_attacks:
                atks = attacks_by_target.get(opt) or []
                if atks:
                    lines.append("  Cross-examination challenges:")
                    for a_txt in atks:
                        lines.append(f"    - {a_txt}")
                else:
                    lines.append("  Cross-examination challenges: (none)")
            cl = closings.get(opt) or {}
            if cl.get("rebuttal"):
                lines.append(f"  Closing rebuttal: {cl['rebuttal']}")
            if cl.get("weakest_point"):
                lines.append(f"  Admitted weakest point: {cl['weakest_point']}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        st = ctx.state or {}
        pool = list(st.get("pool") or [])
        if not pool:
            return []

        t = r + 1
        phase = f"rev:{self.id}" if not subphase else f"rev:{self.id}:{subphase}"

        if r == 1 and subphase == "nominate":
            if not st.get("needs_nomination") or len(pool) != 1:
                return []
            only = pool[0]
            allowed = [lab for lab in (ctx.spec.get("labels") or []) if lab != only]
            if not allowed:
                return []
            seed = (st.get("r0_seeds") or {}).get(only, "")
            seed_line = f'Proposed option rationale: "{seed}"' if seed else ""
            user = "\n\n".join(filter(None, [
                ctx.task,
                f"Only one option is currently on the table: {option_text(ctx, only)}.",
                seed_line,
                "Before a courtroom hearing can begin, nominate the SINGLE strongest competing alternative from the "
                f"remaining choices ({', '.join(allowed)}) and briefly explain why it merits defense.",
                f'Reply with JSON only: {{"rival_label": "<one of {", ".join(allowed)}>", "reason": "<at most 40 words>"}}',
            ]))
            return [Call(
                ctx.run_id, t, phase, "nominator",
                sys_user(_NOMINATOR_SYS, user),
                info={"model_slot": "base", "round": r, "protocol": self.id, "subphase": subphase, "exclude": only},
            )]

        if r == 1 and subphase == "opening":
            assignments = st.get("assignments") or {}
            seeds = st.get("r0_seeds") or {}
            out: list[Call] = []
            for a in ctx.agents:
                assigned = list(assignments.get(a) or [])
                if not assigned:
                    continue
                opts_block = []
                for opt in assigned:
                    note = seeds.get(opt) or ""
                    note_str = f'\n    Seed note: "{note}"' if note else ""
                    opts_block.append(f"  - {option_text(ctx, opt)}{note_str}")
                opt_list_str = ", ".join(assigned)
                user = "\n\n".join([
                    ctx.task,
                    "You have been assigned to write the opening defense brief for the following candidate option(s):\n"
                    + "\n".join(opts_block),
                    "Present the strongest honest clinical case for each assigned option, citing specific findings from "
                    "the case stem. Keep each brief to at most 120 words. Do not mention votes, ranks, or peers.",
                    'Reply with JSON only: {"briefs": [{"option": "<' + opt_list_str + '>", "case": "<at most 120 words>"}]}'
                    + (f" (include exactly {len(assigned)} entries, one for each of: {opt_list_str})" if len(assigned) > 1 else ""),
                ])
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_LAWYER_SYS, user),
                    info={"round": r, "protocol": self.id, "subphase": subphase, "assigned": assigned},
                ))
            return out

        if r == 2 and subphase == "crossexam":
            if len(pool) < 2:
                return []
            assignments = st.get("assignments") or {}
            openings = st.get("openings") or {}
            out = []
            for a in ctx.agents:
                assigned = set(assignments.get(a) or [])
                targets = [opt for opt in pool if opt not in assigned]
                if not targets:
                    continue
                order = list(pool)
                seeded_rng(ctx.run_id, "courtroom", "crossexam_order", a).shuffle(order)
                cases_text = self._format_case_list(ctx, order, openings)
                role_note = (
                    f"You are defending: {', '.join(sorted(assigned))}. Cross-examine each rival case below."
                    if assigned else
                    "You are an independent cross-examiner. Probe each candidate case below."
                )
                target_str = ", ".join(targets)
                user = "\n\n".join([
                    ctx.task,
                    role_note,
                    "Anonymized Opening Statements:\n\n" + cases_text,
                    f"For EACH rival option ({target_str}), write one sharp, stem-grounded attack challenging its key "
                    "clinical claim or identifying a finding that undermines it (at most 60 words per attack).",
                    'Reply with JSON only: {"attacks": [{"target": "<one of ' + target_str + '>", "attack": "<at most 60 words>"}]}',
                ])
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_LAWYER_SYS, user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "subphase": subphase,
                        "targets": targets,
                        "display_order": order,
                    },
                ))
            return out

        if r == 3 and subphase == "closing":
            assignments = st.get("assignments") or {}
            openings = st.get("openings") or {}
            attacks = st.get("attacks") or []
            attacks_by_target: dict[str, list[str]] = {opt: [] for opt in pool}
            for atk in attacks:
                tgt, txt = atk.get("target"), atk.get("attack")
                if tgt in attacks_by_target and txt:
                    attacks_by_target[tgt].append(txt)

            out = []
            for a in ctx.agents:
                assigned = list(assignments.get(a) or [])
                if not assigned:
                    continue
                sections = []
                for opt in assigned:
                    stmt = openings.get(opt) or (st.get("r0_seeds") or {}).get(opt) or "(none)"
                    atks = attacks_by_target.get(opt) or []
                    atk_block = "\n".join(f"    - {x}" for x in atks) if atks else "    - (no challenges raised)"
                    sections.append(
                        f"Option {option_text(ctx, opt)}\n"
                        f"  Your opening: {stmt}\n"
                        f"  Challenges raised against this option:\n{atk_block}"
                    )
                opt_list_str = ", ".join(assigned)
                user = "\n\n".join([
                    ctx.task,
                    "Write the closing argument for your assigned option(s):\n\n" + "\n\n".join(sections),
                    "Answer the challenges directly using case findings (at most 80 words), AND explicitly admit the "
                    "single biggest remaining weakness of your option (at most 35 words). Be candid and concise.",
                    'Reply with JSON only: {"closings": [{"option": "<' + opt_list_str + '>", '
                    '"rebuttal": "<at most 80 words>", "weakest_point": "<at most 35 words>"}]}',
                ])
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_LAWYER_SYS, user),
                    info={"round": r, "protocol": self.id, "subphase": subphase, "assigned": assigned},
                ))
            return out

        if r == 4 and not subphase:
            strict = self._strict_pool()
            fmt = restricted_answer_fmt(ctx.spec, pool) if strict else ctx.fmt
            out = []
            for a in ctx.agents:
                order = _jury_order(ctx.run_id, a, pool)
                record_text = self._format_trial_record(ctx, order, st, include_attacks=True)
                scope_note = (
                    f"Choose among the tried options ({', '.join(pool)})"
                    if strict else
                    "Choose the best answer option overall"
                )
                user = "\n\n".join([
                    ctx.task,
                    "Anonymized Courtroom Trial Record:\n\n" + record_text,
                    f"As an independent juror, weigh the clinical evidence in the case stem against each opening "
                    f"statement, cross-examination challenge, rebuttal, and admitted weakest point. {scope_note} "
                    "and cast your private vote.",
                    fmt,
                ])
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_JUROR_SYS, user),
                    info={
                        "model_slot": "base",
                        "round": r,
                        "protocol": self.id,
                        "jury_order": order,
                        "strict_pool": strict,
                    },
                ))
            return out

        return []

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        info = call.info or {}
        sub = info.get("subphase") or (call.phase.split(":", 2)[2] if call.phase.count(":") >= 2 else "")
        labels = list(ctx.spec.get("labels") or [])
        st = ctx.state or {}
        pool = list(st.get("pool") or [])

        if sub == "nominate":
            obj = safe_json(text)
            if not obj:
                return None
            exclude = info.get("exclude") or (pool[0] if len(pool) == 1 else None)
            lab = norm_label(obj.get("rival_label"), labels)
            if not lab or (exclude and lab == exclude):
                return None
            return {
                "rival_label": lab,
                "reason": short_text(obj.get("reason"), 300),
            }

        if sub == "opening":
            obj = safe_json(text)
            items = obj.get("briefs") if obj else None
            if not isinstance(items, list):
                return None
            assigned = set(info.get("assigned") or (st.get("assignments") or {}).get(call.agent) or pool)
            briefs = []
            seen: set[str] = set()
            for it in items:
                if not isinstance(it, dict):
                    continue
                lab = norm_label(it.get("option"), labels)
                case_txt = short_text(it.get("case"), 1000)
                if lab and case_txt and (not assigned or lab in assigned) and lab not in seen:
                    seen.add(lab)
                    briefs.append({"option": lab, "case": case_txt})
            if assigned and seen != assigned:
                return None
            return {"briefs": briefs} if briefs else None

        if sub == "crossexam":
            obj = safe_json(text)
            items = obj.get("attacks") if obj else None
            if not isinstance(items, list):
                return None
            targets = set(info.get("targets") or pool)
            attacks = []
            seen = set()
            for it in items:
                if not isinstance(it, dict):
                    continue
                lab = norm_label(it.get("target"), labels)
                atk_txt = short_text(it.get("attack"), 500)
                if lab and atk_txt and (not targets or lab in targets) and lab not in seen:
                    seen.add(lab)
                    attacks.append({"target": lab, "attack": atk_txt})
            return {"attacks": attacks} if attacks else None

        if sub == "closing":
            obj = safe_json(text)
            items = obj.get("closings") if obj else None
            if not isinstance(items, list):
                return None
            assigned = set(info.get("assigned") or (st.get("assignments") or {}).get(call.agent) or pool)
            closings = []
            seen = set()
            for it in items:
                if not isinstance(it, dict):
                    continue
                lab = norm_label(it.get("option"), labels)
                reb = short_text(it.get("rebuttal"), 700)
                weak = short_text(it.get("weakest_point"), 300)
                if lab and reb and weak and (not assigned or lab in assigned) and lab not in seen:
                    seen.add(lab)
                    closings.append({"option": lab, "rebuttal": reb, "weakest_point": weak})
            if assigned and seen != assigned:
                return None
            return {"closings": closings} if closings else None

        # Primary juror voting phase (R4).
        allowed = pool if (self._strict_pool() and pool) else None
        return parse_label_in(text, ctx.spec, allowed=allowed)

    def _tied_leaders(self, history: list[dict]) -> list[str]:
        from collections import Counter
        final_votes = history[4] if len(history) > 4 else {}
        vals = [v["label"] for v in (final_votes or {}).values() if isinstance(v, dict) and not v.get("failed") and v.get("label")]
        if not vals:
            return []
        c = Counter(vals).most_common()
        top = c[0][1]
        return sorted(lab for lab, cnt in c if cnt == top)

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        tied = self._tied_leaders(ctx.history)
        if len(tied) > 1:
            return parse_label_in(text, ctx.spec, allowed=tied)
        pool = list((ctx.state or {}).get("pool") or [])
        allowed = pool if (self._strict_pool() and pool) else None
        return parse_label_in(text, ctx.spec, allowed=allowed)

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        tied = self._tied_leaders(history)
        if len(tied) > 1:
            return restricted_answer_fmt(ctx.spec, tied)
        pool = list((state or {}).get("pool") or [])
        if self._strict_pool() and pool:
            return restricted_answer_fmt(ctx.spec, pool)
        return None

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        new_st = copy.deepcopy(state or {})

        if r == 1 and subphase == "nominate":
            if new_st.get("needs_nomination") and len(new_st.get("pool") or []) == 1:
                only = new_st["pool"][0]
                nom = (results or {}).get("nominator")
                pool = [only]
                r0_seeds = dict(new_st.get("r0_seeds") or {})
                if isinstance(nom, dict) and not nom.get("failed"):
                    rival = nom.get("rival_label")
                    if rival and rival != only:
                        pool.append(rival)
                        if nom.get("reason"):
                            r0_seeds[rival] = nom["reason"]
                        new_st["nomination"] = {"rival_label": rival, "reason": nom.get("reason", "")}
                # Deterministic display order so neither option is systematically first.
                seeded_rng(ctx.run_id, "courtroom", "pool_order").shuffle(pool)
                assignments, lawyer_of = _assign_lawyers(pool, ctx.r0, ctx.agents, ctx.run_id)
                new_st["pool"] = pool
                new_st["r0_seeds"] = r0_seeds
                new_st["assignments"] = assignments
                new_st["lawyer_of"] = lawyer_of
                new_st["needs_nomination"] = False
            return new_st

        if r == 1 and subphase == "opening":
            openings = dict(new_st.get("openings") or {})
            for a in sorted(results or {}):
                res = results.get(a)
                if not isinstance(res, dict) or res.get("failed"):
                    continue
                for b in res.get("briefs") or []:
                    opt, txt = b.get("option"), b.get("case")
                    if opt and txt:
                        openings[opt] = txt
            new_st["openings"] = openings
            return new_st

        if r == 2 and subphase == "crossexam":
            attacks = list(new_st.get("attacks") or [])
            for a in sorted(results or {}):
                res = results.get(a)
                if not isinstance(res, dict) or res.get("failed"):
                    continue
                for atk in res.get("attacks") or []:
                    tgt, txt = atk.get("target"), atk.get("attack")
                    if tgt and txt:
                        attacks.append({"target": tgt, "attack": txt})
            new_st["attacks"] = attacks
            return new_st

        if r == 3 and subphase == "closing":
            closings = dict(new_st.get("closings") or {})
            for a in sorted(results or {}):
                res = results.get(a)
                if not isinstance(res, dict) or res.get("failed"):
                    continue
                for cl in res.get("closings") or []:
                    opt = cl.get("option")
                    if opt:
                        closings[opt] = {
                            "rebuttal": cl.get("rebuttal") or "",
                            "weakest_point": cl.get("weakest_point") or "",
                        }
            new_st["closings"] = closings
            return new_st

        return new_st

    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        pool = list((state or {}).get("pool") or [])
        if not pool:
            return None
        order = list(pool)
        seeded_rng(ctx.run_id, "courtroom", "readout").shuffle(order)
        record = self._format_trial_record(ctx, order, state, include_attacks=True)
        tied = self._tied_leaders(history)
        if len(tied) > 1:
            tied_shuf = list(tied)
            seeded_rng(ctx.run_id, "courtroom", "tied_order").shuffle(tied_shuf)
            return f"Tied candidate options (no counts): {', '.join(tied_shuf)}\n\n{record}"
        return record

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        mc = self._max_candidates()
        k = max(2, min(n_agents * max(1, int(k_r0 or 1)), mc if mc is not None else 8))
        if r == 1:
            return 350
        if r == 2:
            return 250 + k * 220
        if r == 3:
            return 300 + k * 240
        return 400 + k * 420
