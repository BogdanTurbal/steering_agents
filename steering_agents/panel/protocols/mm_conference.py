"""Protocol 5: The Morbidity and Mortality Conference (`mm_conference`).

Like a hospital M&M review after an adverse outcome, the panel assumes its leading Round 0 answer proved wrong and
investigates what clue was missed — then flips and runs the exact same symmetric hostile inquest on the main rival
before comparing which failure story is better grounded in actual case facts.
See docs/communication_protocols.md (Protocol 5).
"""
import copy
from collections import Counter

from ...mas import Call, sys_user
from .base import Protocol, RoundCtx, max_r0_k, unique_candidates
from .helpers import (
    dedup_rationales,
    norm_label,
    option_text,
    parse_label_in,
    r0_leader,
    r0_rank_scores,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
    short_text,
    tied_leaders,
)
from .registry import register

_VALID_COMPARE = frozenset({"leader_flawed", "rival_flawed", "neither"})


def _subphase_of(phase: str) -> str:
    if not phase.startswith("rev:"):
        return ""
    rest = phase[4:]
    return rest.split(":", 1)[1] if ":" in rest else ""


def _format_inquest_reports(reports: list[dict], target: str, run_id: str, *seed_parts) -> str:
    """Format anonymized, shuffled M&M inquest reports for a single candidate option."""
    header = f"Inquest assuming {target} proved wrong:"
    if not reports:
        return f"{header}\n  (No valid inquest reports were submitted.)"
    items = list(reports)
    seeded_rng(run_id, "mm_fmt", target, *seed_parts).shuffle(items)
    lines = [header]
    for i, rep in enumerate(items, 1):
        lines.append(
            f"  Report {i}: missed clue = \"{rep['missed_clue']}\"; "
            f"failure story = \"{rep['failure_story']}\"; "
            f"suggested replacement = {rep['replacement']}"
        )
    return "\n".join(lines)


def _format_comparisons(
    comparisons: list[dict],
    leader: str | None,
    rival: str | None,
    run_id: str,
    *seed_parts,
) -> str:
    """Format anonymized, shuffled comparative evaluations using neutral option letters (no leader/rival jargon)."""
    if not comparisons:
        return "(No comparative analyses were submitted.)"
    items = list(comparisons)
    seeded_rng(run_id, "mm_cmp_fmt", *seed_parts).shuffle(items)
    lines = []
    for i, cmp_rep in enumerate(items, 1):
        verdict = cmp_rep.get("better_grounded_inquest")
        if verdict == "leader_flawed" and leader:
            v_txt = f"the inquest finding flaws in ({leader}) is better grounded"
        elif verdict == "rival_flawed" and rival:
            v_txt = f"the inquest finding flaws in ({rival}) is better grounded"
        else:
            v_txt = "neither inquest is decisively stronger"
        lines.append(f"  Review {i} ({v_txt}): {cmp_rep['analysis']}")
    return "\n".join(lines)


def _format_runner_up_clues(ctx: RoundCtx, leader: str, agent: str) -> str:
    """List anonymous runner-up (rank > 1) options without counts as possible missed clues on Ranked Top-2."""
    pool = unique_candidates(ctx.r0)
    runner_ups = sorted(
        lab for lab, entry in pool.items()
        if lab != leader and any(rk > 1 for rk in (entry.get("ranks") or []))
    )
    if not runner_ups:
        return ""
    seeded_rng(ctx.run_id, "mm_clues", agent).shuffle(runner_ups)
    lines = [
        "Anonymous runner-up options raised as secondary possibilities (no counts shown; inspect as possible missed clues):"
    ]
    for lab in runner_ups:
        rat = dedup_rationales(pool[lab], ctx.run_id, "mm_clues", agent, neutralize=True, ignore_rank=True)
        lines.append(f"  - {lab}: {rat}")
    return "\n".join(lines)


@register("mm_conference")
class MMConferenceProtocol(Protocol):
    """Symmetric hospital Morbidity & Mortality failure inquest on leader and main rival."""

    default_orchestrator_policy = "on_tie"

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        if "rounds" in self.params and int(self.params["rounds"]) != 4:
            raise ValueError(f"protocol {self.id}: mm_conference requires rounds=4")

    def n_rounds(self, cfg: dict) -> int:
        return 4

    def subphases(self, r: int, cfg: dict) -> list[str]:
        if r == 1:
            return ["inquest_leader"]
        if r == 2:
            return ["inquest_rival"]
        if r == 3:
            return ["compare"]
        return [""]

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        leader = r0_leader(r0, run_id)
        pool = unique_candidates(r0)
        return {
            "leader": leader,
            "k_r0": max_r0_k(r0),
            "k_pool": len(pool),
            "rival": None,
            "rival_source": None,
            "leader_reports": [],
            "rival_reports": [],
            "comparisons": [],
        }

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        leader = ctx.state.get("leader")
        if leader is None:
            return []
        t = r + 1
        phase = f"rev:{self.id}" if not subphase else f"rev:{self.id}:{subphase}"

        if r == 1 and subphase == "inquest_leader":
            return self._calls_inquest(ctx, t, phase, target=leader, is_leader=True)
        if r == 2 and subphase == "inquest_rival":
            rival = ctx.state.get("rival")
            if rival is None:
                return []
            return self._calls_inquest(ctx, t, phase, target=rival, is_leader=False)
        if r == 3 and subphase == "compare":
            rival = ctx.state.get("rival")
            if rival is None:
                return []
            # Require bilateral evidence on BOTH leader and rival before running comparative grounding
            if not (ctx.state.get("leader_reports") and ctx.state.get("rival_reports")):
                return []
            return self._calls_compare(ctx, t, phase, leader=leader, rival=rival)
        if r == 4 and subphase == "":
            return self._calls_vote(ctx, t, phase, leader=leader, rival=ctx.state.get("rival"))
        return []

    def _calls_inquest(self, ctx: RoundCtx, t: int, phase: str, *, target: str, is_leader: bool) -> list[Call]:
        labels = [lab for lab in (ctx.spec.get("labels") or []) if lab != target]
        allowed_str = ", ".join(labels)
        target_desc = option_text(ctx, target)
        out = []
        for a in ctx.agents:
            parts = [ctx.task]
            if is_leader and ctx.state.get("k_r0", 0) >= 2:
                clues_block = _format_runner_up_clues(ctx, target, a)
                if clues_block:
                    parts.append(clues_block)
            parts.append(
                f"This is a standard diagnostic exercise, not evidence the answer is wrong.\n"
                f"Suppose {target_desc} proved wrong — what clue in the case was missed or misread, "
                f"and what is the strongest replacement?"
            )
            parts.append(
                'Reply with JSON only: {'
                '"missed_clue": "<at most 40 words>", '
                '"failure_story": "<at most 60 words>", '
                f'"replacement": "<one of {allowed_str}>"'
                '}'
            )
            out.append(Call(
                ctx.run_id, t, phase, a,
                sys_user(ctx.base_systems[a], "\n\n".join(parts)),
                info={"round": t - 1, "protocol": self.id, "subphase": _subphase_of(phase), "target": target},
            ))
        return out

    def _calls_compare(self, ctx: RoundCtx, t: int, phase: str, *, leader: str, rival: str) -> list[Call]:
        leader_reports = ctx.state.get("leader_reports") or []
        rival_reports = ctx.state.get("rival_reports") or []
        out = []
        for a in ctx.agents:
            b_leader = _format_inquest_reports(leader_reports, leader, ctx.run_id, "cmp", a, "L")
            b_rival = _format_inquest_reports(rival_reports, rival, ctx.run_id, "cmp", a, "R")
            blocks = [b_leader, b_rival]
            seeded_rng(ctx.run_id, "cmp_order", a).shuffle(blocks)
            user = "\n\n".join([
                ctx.task,
                "Two symmetric M&M failure inquests were conducted (reports are anonymized and shuffled; no vote counts are shown):",
                blocks[0],
                blocks[1],
                (
                    "Compare both inquests strictly against the actual case facts. Which failure story is better "
                    "grounded in concrete case findings rather than invented assumptions or hindsight speculation?\n"
                    f'- "leader_flawed": the inquest finding flaws in {leader} is better grounded.\n'
                    f'- "rival_flawed": the inquest finding flaws in {rival} is better grounded.\n'
                    '- "neither": neither failure story is clearly better grounded.'
                ),
                'Reply with JSON only: {"better_grounded_inquest": "<leader_flawed|rival_flawed|neither>", '
                '"analysis": "<at most 80 words>"}',
            ])
            out.append(Call(
                ctx.run_id, t, phase, a,
                sys_user(ctx.base_systems[a], user),
                info={"round": 3, "protocol": self.id, "subphase": "compare"},
            ))
        return out

    def _calls_vote(self, ctx: RoundCtx, t: int, phase: str, *, leader: str, rival: str | None) -> list[Call]:
        leader_reports = ctx.state.get("leader_reports") or []
        rival_reports = ctx.state.get("rival_reports") or []
        comparisons = ctx.state.get("comparisons") or []
        out = []
        for a in ctx.agents:
            parts = [ctx.task]
            if rival is not None:
                b_leader = _format_inquest_reports(leader_reports, leader, ctx.run_id, "vote", a, "L")
                b_rival = _format_inquest_reports(rival_reports, rival, ctx.run_id, "vote", a, "R")
                blocks = [b_leader, b_rival]
                seeded_rng(ctx.run_id, "vote_order", a).shuffle(blocks)
                parts.extend([
                    "Anonymized M&M Inquest Reports (no vote counts shown):",
                    blocks[0],
                    blocks[1],
                ])
                if comparisons:
                    parts.append("Comparative Grounding Reviews (anonymized, shuffled):")
                    parts.append(_format_comparisons(comparisons, leader, rival, ctx.run_id, "vote", a))
                pair_names = [leader, rival]
                seeded_rng(ctx.run_id, "vote_names", a).shuffle(pair_names)
                parts.append(
                    f"Weighing the actual case facts against both inquests, cast your private final vote for "
                    f"{pair_names[0]}, {pair_names[1]}, or any other option raised if better supported."
                )
            else:
                parts.append(_format_inquest_reports(leader_reports, leader, ctx.run_id, "vote", a, "L"))
                parts.append(
                    f"Weighing the actual case facts and the inquest above, cast your private final vote for "
                    f"{leader} or any other option better supported by the case."
                )
            parts.append(ctx.fmt)
            out.append(Call(
                ctx.run_id, t, phase, a,
                sys_user(ctx.base_systems[a], "\n\n".join(parts)),
                info={"round": 4, "protocol": self.id},
            ))
        return out

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        sub = _subphase_of(call.phase)
        if sub in ("inquest_leader", "inquest_rival"):
            obj = safe_json(text)
            if not obj:
                return None
            labels = ctx.spec.get("labels") or []
            rep = norm_label(obj.get("replacement"), labels)
            forbidden = (call.info or {}).get("target")
            if forbidden is None:
                forbidden = ctx.state.get("leader") if sub == "inquest_leader" else ctx.state.get("rival")
            if rep is None or (forbidden is not None and rep == forbidden):
                return None
            missed_clue = short_text(obj.get("missed_clue"), max_chars=320)
            failure_story = short_text(obj.get("failure_story"), max_chars=480)
            if not missed_clue or not failure_story:
                return None
            return {
                "missed_clue": missed_clue,
                "failure_story": failure_story,
                "replacement": rep,
            }

        if sub == "compare":
            obj = safe_json(text)
            if not obj:
                return None
            verdict = str(obj.get("better_grounded_inquest") or "").strip().lower()
            if verdict not in _VALID_COMPARE:
                return None
            analysis = short_text(obj.get("analysis"), max_chars=600)
            if not analysis:
                return None
            return {"better_grounded_inquest": verdict, "analysis": analysis}

        return super().parse(call, text, ctx)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        new_st = copy.deepcopy(state or {})
        if r == 1 and subphase == "inquest_leader":
            leader = new_st.get("leader")
            reports = []
            for a in ctx.agents:
                res = results.get(a)
                if not res or res.get("failed"):
                    continue
                rep = res.get("replacement")
                if rep and rep != leader:
                    reports.append({
                        "missed_clue": res.get("missed_clue", ""),
                        "failure_story": res.get("failure_story", ""),
                        "replacement": rep,
                    })
            new_st["leader_reports"] = reports

            r0_scores = r0_rank_scores(ctx.r0)
            nom_counts = Counter(rep["replacement"] for rep in reports if rep["replacement"] != leader)
            if nom_counts:
                rng = seeded_rng(ctx.run_id, "rival_select")
                jitter = {lab: rng.random() for lab in sorted(nom_counts)}
                rival = max(nom_counts, key=lambda lab: (nom_counts[lab], r0_scores.get(lab, 0), jitter[lab]))
                new_st["rival"] = rival
                new_st["rival_source"] = "nominated"
            else:
                runners = [lab for lab in r0_scores if lab != leader]
                if runners:
                    rng = seeded_rng(ctx.run_id, "rival_fallback")
                    jitter = {lab: rng.random() for lab in sorted(runners)}
                    new_st["rival"] = max(runners, key=lambda lab: (r0_scores.get(lab, 0), jitter[lab]))
                    new_st["rival_source"] = "r0_runner_up"
                else:
                    new_st["rival"] = None
                    new_st["rival_source"] = None
            return new_st

        if r == 2 and subphase == "inquest_rival":
            rival = new_st.get("rival")
            reports = []
            for a in ctx.agents:
                res = results.get(a)
                if not res or res.get("failed"):
                    continue
                rep = res.get("replacement")
                if rep and rep != rival:
                    reports.append({
                        "missed_clue": res.get("missed_clue", ""),
                        "failure_story": res.get("failure_story", ""),
                        "replacement": rep,
                    })
            new_st["rival_reports"] = reports
            return new_st

        if r == 3 and subphase == "compare":
            comparisons = []
            for a in ctx.agents:
                res = results.get(a)
                if not res or res.get("failed"):
                    continue
                verdict = res.get("better_grounded_inquest")
                if verdict in _VALID_COMPARE:
                    comparisons.append({
                        "better_grounded_inquest": verdict,
                        "analysis": res.get("analysis", ""),
                    })
            new_st["comparisons"] = comparisons
            return new_st

        return new_st

    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        leader = state.get("leader")
        if leader is None:
            return None
        rival = state.get("rival")
        opts = [leader] + ([rival] if rival else [])
        seeded_rng(ctx.run_id, "mm_readout_opts").shuffle(opts)
        parts = [f"M&M Conference Summary (Options examined: {', '.join(opts)}):"]
        blocks = [
            _format_inquest_reports(state.get("leader_reports") or [], leader, ctx.run_id, "readout", "L"),
        ]
        if rival is not None:
            blocks.append(_format_inquest_reports(state.get("rival_reports") or [], rival, ctx.run_id, "readout", "R"))
            seeded_rng(ctx.run_id, "mm_readout_blocks").shuffle(blocks)
        parts.extend(blocks)
        if rival is not None:
            comparisons = state.get("comparisons") or []
            if comparisons:
                parts.append("Comparative Grounding Reviews:")
                parts.append(_format_comparisons(comparisons, leader, rival, ctx.run_id, "readout"))

        tied = tied_leaders(history, 4)
        if len(tied) > 1:
            parts.append(f"Tied leading options from final ballots (choose one): {', '.join(tied)}")

        final_votes = history[4] if len(history) > 4 else {}
        order = list(ctx.agents)
        seeded_rng(ctx.run_id, "readout").shuffle(order)
        vote_lines = ["Final Panel Ballots:"]
        for i, a in enumerate(order):
            v = final_votes.get(a) or {}
            if v.get("failed") or "label" not in v:
                vote_lines.append(f"  Member {chr(65 + i)}: (no valid answer)")
            else:
                rat = f' "{v["rationale"]}"' if v.get("rationale") else ""
                vote_lines.append(f"  Member {chr(65 + i)}: {v['label']}.{rat}")
        parts.append("\n".join(vote_lines))
        return "\n\n".join(parts)

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        tied = tied_leaders(history, 4)
        if len(tied) > 1:
            return restricted_answer_fmt(ctx.spec, tied)
        return None

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        tied = tied_leaders(ctx.history, 4)
        if len(tied) > 1:
            return parse_label_in(text, ctx.spec, allowed=tied)
        return parse_label_in(text, ctx.spec)

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        k_pool = min(n_agents * max(1, int(k_r0 or 1)), 10)
        if r == 1:
            return 300 + k_pool * 80
        if r == 2:
            return 280
        if r == 3:
            return 600 + n_agents * 220
        return 750 + n_agents * 280
