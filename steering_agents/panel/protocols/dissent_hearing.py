"""Protocol 4: The Dissent-First Hearing (`dissent_hearing`).

The minority speaks first and states the single claim its answer depends on. Before voting, every remaining panel
member must restate the dissent fairly in their own words, allow the dissenter to correct any misreadings, and
explicitly rule the key claim REFUTED or CONCEDED without citing peer agreement or headcounts.

Supports `hearings: 1` (default, R = 5 rounds) and `hearings: 2` (R = 9 rounds: two sequential hearings covering the
top-2 distinct minority candidates, followed by the final vote in Round 9).

See docs/communication_protocols.md (Protocol 4) for full specification.
"""
from __future__ import annotations

import copy
from collections import Counter

from ...mas import Call, sys_user
from .base import Protocol, RoundCtx, unique_candidates
from .helpers import (
    dedup_rationales,
    norm_label,
    option_text,
    parse_label_in,
    r0_leader,
    r0_rank_scores,
    safe_json,
    seeded_rng,
    short_text,
)
from .registry import register

_VALID_ORCH_POLICIES = frozenset({"default", "always", "never", "on_tie"})

_DISSENTER_SYS = (
    "You are presenting an alternative diagnostic viewpoint under review in a structured clinical hearing. Be crisp, honest, and "
    "grounded in the case stem. Never mention vote counts, peer headcounts, or rankings."
)
_REVIEWER_SYS = (
    "You are reviewing an alternative diagnostic viewpoint in a structured clinical hearing. You must engage with the "
    "substance of the argument directly using clinical evidence from the case stem. Never mention or rely on peer "
    "agreement or how many clinicians favor any option."
)
_VOTER_SYS = (
    "You are a clinician casting a final private vote after reading a structured dissent-first hearing. Judge strictly "
    "by the medical evidence in the case stem and the merits of the claims examined. Do not cite or rely on peer "
    "agreement or headcounts."
)


def _select_dissents(
    r0: dict[str, dict],
    pool_map: dict[str, dict],
    leader: str,
    run_id: str,
) -> list[str]:
    """Order candidate minority options != leader deterministically.

    Prioritizes split first-choice options by first-choice support, then Ranked Top-2 secondary-only options by
    second-choice support (targeting unanimous-wrong R0 cases where gold appears in rank 2). Ties break by rank-
    weighted score then seeded RNG.
    """
    first_counts: Counter[str] = Counter()
    second_counts: Counter[str] = Counter()
    for rec in (r0 or {}).values():
        if not rec or rec.get("failed"):
            continue
        for c in rec.get("candidates") or []:
            lab = c["label"]
            if lab == leader:
                continue
            if int(c.get("rank", 1)) == 1:
                first_counts[lab] += 1
            else:
                second_counts[lab] += 1

    rscores = r0_rank_scores(r0)
    rng = seeded_rng(run_id, "dissent_hearing", "dissent_pick")
    all_others = sorted(lab for lab in pool_map if lab != leader)
    jitter = {lab: rng.random() for lab in all_others}

    primary_dissents = sorted(
        (lab for lab in all_others if first_counts[lab] > 0),
        key=lambda lab: (first_counts[lab], rscores.get(lab, 0), jitter[lab]),
        reverse=True,
    )
    secondary_dissents = sorted(
        (lab for lab in all_others if first_counts[lab] == 0 and second_counts[lab] > 0),
        key=lambda lab: (second_counts[lab], rscores.get(lab, 0), jitter[lab]),
        reverse=True,
    )
    return primary_dissents + secondary_dissents


def _pick_dissenter_agent(
    entry: dict,
    agents: tuple[str, ...],
    run_id: str,
    h_idx: int,
    dissent_label: str,
) -> str:
    """Deterministically pick an agent who proposed dissent_label (preferring rank-1 endorsers)."""
    ends = [e for e in (entry.get("endorsements") or []) if e.get("agent") in agents]
    if not ends:
        return agents[0]
    best_rank = min(e["rank"] for e in ends)
    top_agents = sorted({e["agent"] for e in ends if e["rank"] == best_rank})
    rng = seeded_rng(run_id, "dissent_hearing", "dissenter", h_idx, dissent_label)
    return rng.choice(top_agents)


@register("dissent_hearing")
class DissentHearingProtocol(Protocol):
    """Dissent-first structured hearing requiring restatement and explicit REFUTED/CONCEDED rulings."""

    default_orchestrator_policy = "on_tie"

    def _n_hearings(self) -> int:
        return int(self.params.get("hearings", 1))

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        n = int((cfg.get("agents") or {}).get("n", 0))
        if n < 2:
            raise ValueError(f"protocol {self.id}: requires agents.n >= 2, got {n}")
        nh = self._n_hearings()
        if nh not in (1, 2):
            raise ValueError(f"protocol {self.id}: hearings must be 1 or 2, got {nh}")
        expected_r = 5 if nh == 1 else 9
        if "rounds" in self.params and int(self.params["rounds"]) != expected_r:
            raise ValueError(f"protocol {self.id}: hearings={nh} requires rounds={expected_r}")
        pol = str(self.params.get("orchestrator_policy", self.default_orchestrator_policy))
        if pol not in _VALID_ORCH_POLICIES:
            raise ValueError(f"protocol {self.id}: invalid orchestrator_policy {pol!r}")

    def n_rounds(self, cfg: dict) -> int:
        # 1 hearing: R1-R4 hearing + R5 vote. 2 hearings: R1-R4 hearing 1, R5-R8 hearing 2, R9 vote.
        return 5 if self._n_hearings() == 1 else 9

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        return str(self.params.get("orchestrator_policy", "on_tie"))

    def subphases(self, r: int, cfg: dict) -> list[str]:
        nr = self.n_rounds(cfg)
        if r == nr:
            return [""]
        if 1 <= r < nr:
            pos = (r - 1) % 4
            return [["present"], ["restate"], ["correct"], ["answer"]][pos]
        return []

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        agents = tuple(f"a{i + 1}" for i in range(int((cfg.get("agents") or {}).get("n", 4))))
        pool_map = unique_candidates(r0)
        leader = r0_leader(r0, run_id)
        if not pool_map or leader is None:
            return {
                "k_r0": 0,
                "leader": None,
                "leader_seed": "",
                "hearings": [],
            }

        leader_seed = dedup_rationales(pool_map[leader], run_id, "dissent_hearing", leader)
        ordered = _select_dissents(r0, pool_map, leader, run_id)
        hearings: list[dict] = []

        if not ordered:
            # K = 1 unanimous R0: deterministically appoint one agent to nominate & argue strongest rival != leader.
            app_rng = seeded_rng(run_id, "dissent_appoint")
            d_agent = app_rng.choice(list(agents))
            hearings.append({
                "index": 0,
                "dissent": None,
                "appointed": True,
                "dissenter_agent": d_agent,
                "reviewers": [a for a in agents if a != d_agent],
                "seed_rationale": "",
                "presentation": None,
                "restatements": {},
                "correction": None,
                "answers": {},
            })
        else:
            for h_idx, d_lab in enumerate(ordered[: self._n_hearings()]):
                d_agent = _pick_dissenter_agent(pool_map[d_lab], agents, run_id, h_idx, d_lab)
                hearings.append({
                    "index": h_idx,
                    "dissent": d_lab,
                    "appointed": False,
                    "dissenter_agent": d_agent,
                    "reviewers": [a for a in agents if a != d_agent],
                    "seed_rationale": dedup_rationales(pool_map[d_lab], run_id, "dissent_hearing", d_lab),
                    "presentation": None,
                    "restatements": {},
                    "correction": None,
                    "answers": {},
                })

        return {
            "k_r0": len(pool_map),
            "leader": leader,
            "leader_seed": leader_seed,
            "hearings": hearings,
        }

    def _effective_dissent(self, h: dict) -> tuple[str | None, str, str]:
        """Return (label, case_text, key_claim) for a hearing, falling back cleanly to seed rationale if needed."""
        pres = h.get("presentation") or {}
        lab = pres.get("dissent_label") or h.get("dissent")
        case_txt = pres.get("case") or h.get("seed_rationale") or ""
        key_claim = pres.get("key_claim") or "(key claim not separately stated)"
        return lab, case_txt, key_claim

    def _format_hearing_transcript(
        self,
        ctx: RoundCtx,
        h: dict,
        *,
        viewer: str | None = None,
        header: str = "Dissent-First Hearing",
    ) -> str:
        lab, case_txt, key_claim = self._effective_dissent(h)
        if not lab:
            return f"{header}: (no alternative option presented)"
        leader = (ctx.state or {}).get("leader")
        lines = [f"{header}:"]
        if leader:
            lines.append(f"  Option under review against: {option_text(ctx, leader)}")
        lines.append(f"  Alternative option under review: {option_text(ctx, lab)}")
        if case_txt:
            lines.append(f"  Dissenter case: {case_txt}")
        lines.append(f"  Key claim: {key_claim}")

        restatements = h.get("restatements") or {}
        answers = h.get("answers") or {}
        corr = h.get("correction") or {}

        reviewers = list(h.get("reviewers") or [])
        if viewer is not None:
            seeded_rng(ctx.run_id, "dissent_hearing", "vote_order", viewer, h.get("index", 0)).shuffle(reviewers)
        else:
            seeded_rng(ctx.run_id, "dissent_hearing", "restate_order", h.get("index", 0)).shuffle(reviewers)

        if restatements:
            lines.append("  Reviewer restatements and objections:")
            for idx, rev_a in enumerate(reviewers, 1):
                rs = restatements.get(rev_a)
                if not rs:
                    continue
                lines.append(
                    f"    Reviewer {idx}: Restatement: {rs.get('restatement', '')} | "
                    f"Objection: {rs.get('objection', '')}"
                )
        if corr.get("corrections") or corr.get("reply"):
            lines.append("  Dissenter corrections & reply:")
            if corr.get("corrections"):
                lines.append(f"    Corrections: {corr['corrections']}")
            if corr.get("reply"):
                lines.append(f"    Reply: {corr['reply']}")
        if answers:
            lines.append("  Reviewer rulings on the key claim:")
            for idx, rev_a in enumerate(reviewers, 1):
                ans = answers.get(rev_a)
                if not ans:
                    continue
                lines.append(f"    Reviewer {idx}: {ans.get('verdict', '')} — {ans.get('reason', '')}")
        return "\n".join(lines)

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        st = ctx.state or {}
        hearings = st.get("hearings") or []
        leader = st.get("leader")
        if not leader or not hearings:
            return []

        t = r + 1
        nr = self.n_rounds(ctx.cfg)
        phase = f"rev:{self.id}" if not subphase else f"rev:{self.id}:{subphase}"

        # Final primary voting round.
        if r == nr and not subphase:
            out = []
            for a in ctx.agents:
                voter_blocks = [
                    self._format_hearing_transcript(
                        ctx,
                        h,
                        viewer=a,
                        header=(f"Hearing {idx + 1}" if len(hearings) > 1 else "Hearing Exchange"),
                    )
                    for idx, h in enumerate(hearings)
                ]
                user = "\n\n".join([
                    ctx.task,
                    "\n\n".join(voter_blocks),
                    "Based strictly on the medical evidence in the case stem and the claims examined above, "
                    "cast your private final vote. Do not base your decision on peer agreement or headcounts.",
                    'Reply with JSON only: {"label": "<one of '
                    + ", ".join(ctx.spec.get("labels") or [])
                    + '>", "rationale": "<at most 60 words>", "key_claim_refuted": true|false}',
                ])
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_VOTER_SYS, user),
                    info={"round": r, "protocol": self.id},
                ))
            return out

        h_idx = (r - 1) // 4
        if h_idx < 0 or h_idx >= len(hearings):
            return []
        h = hearings[h_idx]
        d_agent = h["dissenter_agent"]
        reviewers = list(h.get("reviewers") or [])
        leader_seed = st.get("leader_seed") or ""
        leader_line = (
            f'Current option under challenge: {option_text(ctx, leader)}'
            + (f' (rationale: "{leader_seed}")' if leader_seed else "")
        )

        if subphase == "present":
            labels = list(ctx.spec.get("labels") or [])
            if h.get("dissent") is not None:
                d_lab = h["dissent"]
                seed = h.get("seed_rationale") or ""
                seed_line = f'Seed rationale for {d_lab}: "{seed}"' if seed else ""
                user = "\n\n".join(filter(None, [
                    ctx.task,
                    leader_line,
                    f"You are presenting the case for the alternative under review: {option_text(ctx, d_lab)}.",
                    seed_line,
                    f"Make the sharpest honest clinical case for {d_lab} using case findings (at most 100 words), "
                    "and state the ONE key claim on which this option hinges (at most 35 words). Do not mention votes.",
                    f'Reply with JSON only: {{"dissent_label": "{d_lab}", "case": "<at most 100 words>", '
                    '"key_claim": "<at most 35 words>"}',
                ]))
                expected_lab = d_lab
            else:
                allowed = [lab for lab in labels if lab != leader]
                if not allowed:
                    return []
                allowed_str = ", ".join(allowed)
                user = "\n\n".join([
                    ctx.task,
                    leader_line,
                    f"Nominate the single strongest alternative option from ({allowed_str}), make the sharpest honest "
                    "clinical case for it using case findings (at most 100 words), and state the ONE key claim on "
                    "which it hinges (at most 35 words). Do not mention votes.",
                    f'Reply with JSON only: {{"dissent_label": "<one of {allowed_str}>", "case": "<at most 100 words>", '
                    '"key_claim": "<at most 35 words>"}',
                ])
                expected_lab = None
            return [Call(
                ctx.run_id, t, phase, d_agent,
                sys_user(_DISSENTER_SYS, user),
                info={
                    "round": r,
                    "protocol": self.id,
                    "subphase": subphase,
                    "hearing_index": h_idx,
                    "expected_dissent": expected_lab,
                    "exclude_label": leader,
                },
            )]

        lab, case_txt, key_claim = self._effective_dissent(h)
        if not lab:
            return []

        if subphase == "restate":
            out = []
            for a in reviewers:
                user = "\n\n".join([
                    ctx.task,
                    leader_line,
                    f"Case presented for the alternative under review {option_text(ctx, lab)}:\n"
                    f"  Case: {case_txt or '(no elaboration provided)'}\n"
                    f"  Key claim: {key_claim}",
                    "Before judging it, fairly restate this position in your own words (steelman, at most 60 "
                    "words) and state the exact point you object to (or agree with) based on case facts (at most 60 "
                    "words). Do not mention votes or peer agreement.",
                    'Reply with JSON only: {"restatement": "<at most 60 words>", "objection": "<at most 60 words>"}',
                ])
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_REVIEWER_SYS, user),
                    info={"round": r, "protocol": self.id, "subphase": subphase, "hearing_index": h_idx},
                ))
            return out

        if subphase == "correct":
            restatements = h.get("restatements") or {}
            rev_order = list(reviewers)
            seeded_rng(ctx.run_id, "dissent_hearing", "restate_order", h_idx).shuffle(rev_order)
            rs_lines = []
            for idx, rev_a in enumerate(rev_order, 1):
                rs = restatements.get(rev_a)
                if not rs:
                    continue
                rs_lines.append(
                    f"  Reviewer {idx}:\n"
                    f"    Restatement: {rs.get('restatement', '')}\n"
                    f"    Objection: {rs.get('objection', '')}"
                )
            if not rs_lines:
                return []
            user = "\n\n".join([
                ctx.task,
                f"Your case for the alternative under review {option_text(ctx, lab)}:\n"
                f"  Case: {case_txt or '(none)'}\n"
                f"  Key claim: {key_claim}",
                "Anonymized reviewer restatements and objections:\n" + "\n".join(rs_lines),
                "Correct any misreadings of your position (at most 80 words) and reply directly to the specific "
                "objections raised using case findings (at most 80 words). Do not mention votes.",
                'Reply with JSON only: {"corrections": "<at most 80 words>", "reply": "<at most 80 words>"}',
            ])
            return [Call(
                ctx.run_id, t, phase, d_agent,
                sys_user(_DISSENTER_SYS, user),
                info={"round": r, "protocol": self.id, "subphase": subphase, "hearing_index": h_idx},
            )]

        if subphase == "answer":
            corr = h.get("correction") or {}
            restatements = h.get("restatements") or {}
            out = []
            for a in reviewers:
                own_rs = restatements.get(a) or {}
                own_block = (
                    f"Your earlier restatement & objection:\n"
                    f"  Restatement: {own_rs.get('restatement', '(none)')}\n"
                    f"  Objection: {own_rs.get('objection', '(none)')}"
                    if own_rs else ""
                )
                corr_block = (
                    f"Dissenter's corrections & reply:\n"
                    f"  Corrections: {corr.get('corrections', '(none)')}\n"
                    f"  Reply: {corr.get('reply', '(none)')}"
                    if corr else "Dissenter's corrections & reply: (no reply received)"
                )
                user = "\n\n".join(filter(None, [
                    ctx.task,
                    leader_line,
                    f"Alternative position under review for {option_text(ctx, lab)}:\n"
                    f"  Case: {case_txt or '(none)'}\n"
                    f"  Key claim: {key_claim}",
                    own_block,
                    corr_block,
                    "Issue a direct ruling on this position's key claim: either REFUTED (with specific case or medical "
                    "proof) or CONCEDED. Citing peer agreement or how many clinicians agree is strictly forbidden.",
                    'Reply with JSON only: {"verdict": "REFUTED|CONCEDED", "reason": "<at most 60 words>"}',
                ]))
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(_REVIEWER_SYS, user),
                    info={"round": r, "protocol": self.id, "subphase": subphase, "hearing_index": h_idx},
                ))
            return out

        return []

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        info = call.info or {}
        sub = info.get("subphase") or (call.phase.split(":", 2)[2] if call.phase.count(":") >= 2 else "")
        labels = list(ctx.spec.get("labels") or [])

        if sub == "present":
            obj = safe_json(text)
            if not obj:
                return None
            lab = norm_label(obj.get("dissent_label"), labels)
            if not lab:
                return None
            expected = info.get("expected_dissent")
            exclude = info.get("exclude_label") or (ctx.state or {}).get("leader")
            if expected is not None and lab != expected:
                return None
            if exclude is not None and lab == exclude:
                return None
            case_txt = short_text(obj.get("case"), 850)
            key_claim = short_text(obj.get("key_claim"), 300)
            if not case_txt or not key_claim:
                return None
            return {"dissent_label": lab, "case": case_txt, "key_claim": key_claim}

        if sub == "restate":
            obj = safe_json(text)
            if not obj:
                return None
            rs = short_text(obj.get("restatement"), 500)
            ob = short_text(obj.get("objection"), 500)
            if not rs or not ob:
                return None
            return {"restatement": rs, "objection": ob}

        if sub == "correct":
            obj = safe_json(text)
            if not obj:
                return None
            corr = short_text(obj.get("corrections"), 700)
            reply = short_text(obj.get("reply"), 700)
            if not corr and not reply:
                return None
            return {"corrections": corr, "reply": reply}

        if sub == "answer":
            obj = safe_json(text)
            if not obj:
                return None
            verdict_raw = str(obj.get("verdict") or "").strip().upper()
            if verdict_raw not in ("REFUTED", "CONCEDED"):
                return None
            reason = short_text(obj.get("reason"), 500)
            if not reason:
                return None
            return {"verdict": verdict_raw, "reason": reason}

        # Primary final voting phase.
        parsed = parse_label_in(text, ctx.spec)
        if parsed is None:
            return None
        obj = safe_json(text)
        if isinstance(obj, dict) and "key_claim_refuted" in obj:
            v = obj.get("key_claim_refuted")
            if isinstance(v, bool):
                parsed = dict(parsed, key_claim_refuted=v)
            elif isinstance(v, str) and v.strip().lower() in ("true", "false"):
                parsed = dict(parsed, key_claim_refuted=(v.strip().lower() == "true"))
        return parsed

    def _tied_leaders(self, history: list[dict], cfg: dict) -> list[str]:
        from collections import Counter
        nr = self.n_rounds(cfg)
        final_votes = history[nr] if len(history) > nr else {}
        vals = [v["label"] for v in (final_votes or {}).values() if isinstance(v, dict) and not v.get("failed") and v.get("label")]
        if not vals:
            return []
        c = Counter(vals).most_common()
        top = c[0][1]
        return sorted(lab for lab, cnt in c if cnt == top)

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        tied = self._tied_leaders(ctx.history, ctx.cfg)
        if len(tied) > 1:
            return parse_label_in(text, ctx.spec, allowed=tied)
        return parse_label_in(text, ctx.spec)

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        tied = self._tied_leaders(history, ctx.cfg)
        if len(tied) > 1:
            from .helpers import restricted_answer_fmt
            return restricted_answer_fmt(ctx.spec, tied)
        return None

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        new_st = copy.deepcopy(state or {})
        hearings = new_st.get("hearings") or []
        if not hearings or not subphase:
            return new_st

        h_idx = (r - 1) // 4
        if h_idx < 0 or h_idx >= len(hearings):
            return new_st
        h = hearings[h_idx]
        d_agent = h["dissenter_agent"]

        if subphase == "present":
            res = (results or {}).get(d_agent)
            if isinstance(res, dict) and not res.get("failed"):
                h["presentation"] = {
                    "dissent_label": res.get("dissent_label"),
                    "case": res.get("case", ""),
                    "key_claim": res.get("key_claim", ""),
                }
            return new_st

        if subphase == "restate":
            restatements = dict(h.get("restatements") or {})
            for a in sorted(results or {}):
                res = results.get(a)
                if isinstance(res, dict) and not res.get("failed"):
                    restatements[a] = {
                        "restatement": res.get("restatement", ""),
                        "objection": res.get("objection", ""),
                    }
            h["restatements"] = restatements
            return new_st

        if subphase == "correct":
            res = (results or {}).get(d_agent)
            if isinstance(res, dict) and not res.get("failed"):
                h["correction"] = {
                    "corrections": res.get("corrections", ""),
                    "reply": res.get("reply", ""),
                }
            return new_st

        if subphase == "answer":
            answers = dict(h.get("answers") or {})
            for a in sorted(results or {}):
                res = results.get(a)
                if isinstance(res, dict) and not res.get("failed"):
                    answers[a] = {
                        "verdict": res.get("verdict", ""),
                        "reason": res.get("reason", ""),
                    }
            h["answers"] = answers
            return new_st

        return new_st

    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        hearings = (state or {}).get("hearings") or []
        if not hearings:
            return None
        blocks = []
        for idx, h in enumerate(hearings):
            lab, _case, _kc = self._effective_dissent(h)
            if not lab:
                continue
            header = f"Hearing {idx + 1}" if len(hearings) > 1 else "Dissent-First Hearing Summary"
            blocks.append(self._format_hearing_transcript(ctx, h, viewer=None, header=header))
        if not blocks:
            return None
        body = "\n\n".join(blocks)
        tied = self._tied_leaders(history, ctx.cfg)
        if len(tied) > 1:
            tied_shuf = list(tied)
            seeded_rng(ctx.run_id, "dissent_tied").shuffle(tied_shuf)
            return f"Tied candidate options (no counts): {', '.join(tied_shuf)}\n\n{body}"
        return body

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        nh = self._n_hearings()
        if r == self.n_rounds({}):
            return 550 * nh + max(0, n_agents - 1) * 200 * nh
        pos = (r - 1) % 4
        return [280, 320, 520, 480][pos]
