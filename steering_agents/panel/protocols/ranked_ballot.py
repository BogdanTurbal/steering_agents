"""Protocol 6: The Persistent Ranked-Choice Ballot (`ranked_ballot`).

Agents maintain an ordered top-k differential diagnosis in every round (never collapsing to a single letter before the
final readout). Behind the scenes, hidden Borda scoring narrows the surviving `active_slate` when `funnel=True`
(keeping ties at the cutoff so tied contenders are never dropped arbitrarily). Vote counts and Borda scores are never
shown to agents. The authoritative final decision (`dec:ranked_ballot`) is computed via Instant-Runoff Voting (IRV) or
Borda, while logging `irv_winner`, `borda_winner`, `rank1_plurality`, and `irv_trace` side by side.

See docs/communication_protocols.md (Protocol 6).
"""
import copy
from collections import Counter

from ...mas import Call, sys_user
from .. import spec as S
from .base import Protocol, RoundCtx, unique_candidates
from .helpers import (
    dedup_rationales,
    norm_label,
    option_text,
    rank_tag,
    render_subset,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
)
from .registry import register

_FUNNEL_CAPS = {
    2: 6,
    3: 4,
    4: 3,
}


def _extract_ballot(ans: dict | None, labels: list[str], allowed: set[str] | None = None) -> list[str]:
    """Extract an ordered list of distinct valid option labels from an answer dict."""
    if not ans or ans.get("failed"):
        return []
    out: list[str] = []
    seen: set[str] = set()
    items = ans.get("answers")
    if isinstance(items, list) and items:
        for x in items:
            if not isinstance(x, dict):
                continue
            lab = norm_label(x.get("label"), labels)
            if lab is not None and (allowed is None or lab in allowed) and lab not in seen:
                seen.add(lab)
                out.append(lab)
        if out:
            return out
    if "label" in ans and ans["label"] is not None:
        lab = norm_label(ans["label"], labels)
        if lab is not None and (allowed is None or lab in allowed):
            return [lab]
    return []


def _borda_scores(ballots: list[list[str]], k: int, slate: list[str] | None = None) -> dict[str, int]:
    """Compute hidden Borda points w_j = k - j (j = 0..k-1)."""
    scores: dict[str, int] = {lab: 0 for lab in (slate or [])}
    for b in ballots:
        for j, lab in enumerate(b[:k]):
            scores[lab] = scores.get(lab, 0) + max(0, k - j)
    return scores


def _rank1_plurality(ballots: list[list[str]]) -> str | None:
    """Return strict rank-1 plurality winner, or None on tie/empty."""
    firsts = [b[0] for b in ballots if b]
    if not firsts:
        return None
    mc = Counter(firsts).most_common()
    if len(mc) == 1 or mc[0][1] > mc[1][1]:
        return mc[0][0]
    return None


def _run_irv(
    ballots: list[list[str]],
    borda_scores: dict[str, int],
    labels: list[str],
    run_id: str,
) -> tuple[str | None, list[str], list[dict], str]:
    """Run Instant-Runoff Voting on final ballots.

    Returns (winner_or_None, tied_finalists, irv_trace, method_tag).
    Iteratively eliminates the lowest rank-1 active label and transfers ballots to the next surviving preference.
    Ties for elimination are broken by lowest final Borda score, then deterministically via `seeded_rng`.
    When all surviving candidates are tied at the same rank-1 count, final Borda score breaks the tie if unique;
    otherwise returns `(None, best_tied, trace, "irv_exact_tie")`.
    """
    order_idx = {lab: i for i, lab in enumerate(labels)}
    remaining = sorted(
        {lab for b in ballots for lab in b},
        key=lambda x: order_idx.get(x, len(labels)),
    )
    if not remaining:
        return None, [], [], "no_valid_ballots"

    trace: list[dict] = []
    while remaining:
        rem_set = set(remaining)
        counts: dict[str, int] = {lab: 0 for lab in remaining}
        for b in ballots:
            top = next((lab for lab in b if lab in rem_set), None)
            if top is not None:
                counts[top] += 1
        total_active = sum(counts.values())
        step: dict = {
            "remaining": list(remaining),
            "counts": dict(counts),
            "total_active": total_active,
        }
        if total_active == 0:
            step["reason"] = "no_active_ballots"
            trace.append(step)
            break

        max_cnt = max(counts.values())
        min_cnt = min(counts.values())

        # Strict majority winner
        leaders = [lab for lab in remaining if counts[lab] == max_cnt]
        if len(leaders) == 1 and max_cnt > total_active / 2:
            winner = leaders[0]
            step["winner"] = winner
            step["reason"] = "majority"
            trace.append(step)
            return winner, [winner], trace, "irv_majority"

        # All remaining options tied at equal rank-1 support
        if min_cnt == max_cnt:
            max_b = max(borda_scores.get(lab, 0) for lab in remaining)
            best_b = [lab for lab in remaining if borda_scores.get(lab, 0) == max_b]
            if len(best_b) == 1:
                winner = best_b[0]
                step["winner"] = winner
                step["reason"] = "tiebreak_borda"
                step["tied_before_borda"] = list(remaining)
                trace.append(step)
                return winner, [winner], trace, "irv_tiebreak_borda"
            step["tied"] = list(best_b)
            step["reason"] = "exact_tie"
            trace.append(step)
            return None, best_b, trace, "irv_exact_tie"

        # Eliminate lowest rank-1 active label
        lowest = [lab for lab in remaining if counts[lab] == min_cnt]
        if len(lowest) == 1:
            elim = lowest[0]
            elim_reason = "lowest_rank1"
        else:
            min_lb = min(borda_scores.get(lab, 0) for lab in lowest)
            worst_lb = [lab for lab in lowest if borda_scores.get(lab, 0) == min_lb]
            if len(worst_lb) == 1:
                elim = worst_lb[0]
                elim_reason = "lowest_rank1_then_borda"
            else:
                elim = seeded_rng(run_id, "irv_elim", len(trace)).choice(sorted(worst_lb))
                elim_reason = "lowest_rank1_borda_seeded"
        step["eliminated"] = elim
        step["elim_reason"] = elim_reason
        trace.append(step)
        remaining.remove(elim)

    return None, [], trace, "no_winner"


@register("ranked_ballot")
class RankedBallotProtocol(Protocol):
    """Multi-round ranked top-k differential with hidden Borda slate funnel and IRV/Borda native readout."""

    default_orchestrator_policy = "on_tie"
    may_require_orchestrator = True

    def _effective_k(self, spec: dict) -> int:
        labels = spec.get("labels") or []
        raw_k = int(self.params.get("k", 3))
        return max(1, min(raw_k, len(labels))) if labels else max(1, raw_k)

    def _funnel_enabled(self) -> bool:
        return bool(self.params.get("funnel", True))

    def _reveal_rank_tags(self) -> bool:
        return bool(self.params.get("reveal_rank_tags", False))

    def _readout_mode(self) -> str:
        return str(self.params.get("readout_mode", "irv"))

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        k = int(self.params.get("k", 3))
        if k < 1:
            raise ValueError(f"protocol {self.id}: k must be >= 1, got {k}")
        mode = self._readout_mode()
        if mode not in ("irv", "borda"):
            raise ValueError(f"protocol {self.id}: readout_mode must be 'irv' or 'borda', got {mode!r}")

    def n_rounds(self, cfg: dict) -> int:
        return int(self.params.get("rounds", cfg.get("rounds", 5)))

    def subphases(self, r: int, cfg: dict) -> list[str]:
        return [""]

    def _funnel_cap(self, next_r: int, n_labels: int) -> int:
        if n_labels <= 0:
            return 0
        min_keep = min(2, n_labels)
        if not self._funnel_enabled() or next_r <= 1:
            return n_labels
        cap = _FUNNEL_CAPS.get(next_r, 2)
        return max(min_keep, min(n_labels, cap))

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        spec = cfg.get("benchmark_spec") or {}
        labels = list(spec.get("labels") or [])
        r0_pool = unique_candidates(r0)
        if not labels:
            labels = list(r0_pool.keys())
        k = self._effective_k(spec)
        return {
            "run_id": run_id,
            "k": k,
            "abstained": (len(r0_pool) == 0),
            "funnel": self._funnel_enabled(),
            "reveal_rank_tags": self._reveal_rank_tags(),
            "readout_mode": self._readout_mode(),
            "active_slate_per_round": {"1": list(labels)},
            "borda_history": {},
            "endorsements_by_round": {},
            "irv_trace": [],
        }

    def _slate_for_round(self, state: dict, spec: dict, r: int) -> list[str]:
        labels = list(spec.get("labels") or [])
        slates = state.get("active_slate_per_round") or {}
        slate = slates.get(str(r)) or slates.get(r)
        if slate:
            return list(slate)
        return labels

    def _endorsement_pool(self, ctx: RoundCtx, r: int) -> dict[str, dict]:
        """Build count-free endorsement pool for round r from round r - 1 (or normalized R0 when r == 1)."""
        if r == 1:
            return unique_candidates(ctx.r0)
        by_round = ctx.state.get("endorsements_by_round") or {}
        # Prefer most recent non-empty endorsement for each label so surviving options retain context.
        pool: dict[str, dict] = {}
        for prev_r in range(1, r):
            rdata = by_round.get(str(prev_r)) or {}
            for lab, entry in rdata.items():
                if entry and entry.get("endorsements"):
                    pool[lab] = entry
        if not pool:
            return unique_candidates(ctx.r0)
        # Backfill any option that had no round r-1 endorsement from R0
        r0_pool = unique_candidates(ctx.r0)
        for lab, entry in r0_pool.items():
            pool.setdefault(lab, entry)
        return pool

    def _format_own_previous(self, ctx: RoundCtx, r: int, agent: str) -> str:
        if r == 1:
            rec = ctx.r0.get(agent)
            if not rec or rec.get("failed") or not rec.get("candidates"):
                return "(no valid initial answer)"
            lines = []
            for c in rec["candidates"]:
                rat = (c.get("rationale") or "").strip()
                txt = f'"{rat}"' if rat else "(no rationale)"
                lines.append(f"  {c['rank']}. {c['label']} — {txt}")
            return "\n".join(lines)
        prev_ans = (ctx.history[r - 1] if r - 1 < len(ctx.history) else {}).get(agent)
        if not prev_ans or prev_ans.get("failed"):
            return "(no valid answer in the previous round)"
        items = prev_ans.get("answers")
        if isinstance(items, list) and items:
            lines = []
            for idx, c in enumerate(items, 1):
                rat = (c.get("rationale") or "").strip()
                txt = f'"{rat}"' if rat else "(no rationale)"
                lines.append(f"  {idx}. {c.get('label', '?')} — {txt}")
            return "\n".join(lines)
        lab = prev_ans.get("label")
        rat = (prev_ans.get("rationale") or "").strip()
        if lab is not None:
            return f'  1. {lab} — "{rat}"' if rat else f"  1. {lab}"
        return "(no valid answer in the previous round)"

    def _ballot_fmt(self, active_slate: list[str], m: int) -> str:
        al = ", ".join(active_slate)
        one = f'{{"label": "<one of {al}>", "rationale": "<at most 30 words>"}}'
        if m == 1:
            return (
                f'Reply with JSON only: {{"answers": [{one}]}} '
                "(exactly 1 option from the surviving slate)."
            )
        return (
            f'Reply with JSON only: {{"answers": [{", ".join([one] * m)}]}} '
            f"(provide EXACTLY {m} distinct options from the surviving slate, ordered from most to least likely)."
        )

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        if ctx.state.get("abstained"):
            return []
        labels = list(ctx.spec.get("labels") or [])
        active_slate = self._slate_for_round(ctx.state, ctx.spec, r)
        if not active_slate:
            return []
        k = int(ctx.state.get("k", self._effective_k(ctx.spec)))
        m = min(k, len(active_slate))
        reveal_tags = bool(ctx.state.get("reveal_rank_tags", self._reveal_rank_tags()))
        pool = self._endorsement_pool(ctx, r)
        total_r = self.n_rounds(ctx.cfg)
        t = r + 1
        phase = f"rev:{self.id}"
        ballot_fmt = self._ballot_fmt(active_slate, m)

        out: list[Call] = []
        for a in ctx.agents:
            shuffled = list(active_slate)
            seeded_rng(ctx.run_id, "rb_slate", r, a).shuffle(shuffled)
            slate_lines = []
            for lab in shuffled:
                opt_txt = option_text(ctx, lab)
                entry = pool.get(lab)
                tag = ""
                if reveal_tags and entry:
                    tag = f" [{rank_tag(entry)}]"
                if entry and any((e.get("rationale") or "").strip() for e in (entry.get("endorsements") or [])):
                    rat = dedup_rationales(entry, ctx.run_id, f"r{r}", a)
                    slate_lines.append(f"  - {opt_txt}{tag}: \"{rat}\"")
                else:
                    slate_lines.append(f"  - {opt_txt}{tag}")
            own_block = self._format_own_previous(ctx, r, a)
            intro = (
                f"Round {r} of {total_r} (Ranked-Choice Differential Diagnosis). "
                "Update your ordered differential using only the surviving active slate below "
                "(order is randomized; no vote counts are shown)."
            )
            user = "\n\n".join([
                ctx.task,
                intro,
                f"Your previous ranked list:\n{own_block}",
                "Surviving active slate:\n" + "\n".join(slate_lines),
                ballot_fmt,
            ])
            out.append(Call(
                ctx.run_id,
                t,
                phase,
                a,
                sys_user(ctx.base_systems[a], user),
                info={
                    "round": r,
                    "protocol": self.id,
                    "active_slate": list(active_slate),
                    "m": m,
                    "model_slot": a,
                },
            ))
        return out

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        r = call.t - 1
        active_slate = list((call.info or {}).get("active_slate") or self._slate_for_round(ctx.state, ctx.spec, r))
        if not active_slate:
            return None
        active_set = set(active_slate)
        k = int(ctx.state.get("k", self._effective_k(ctx.spec)))
        m = min(k, len(active_slate))
        obj = safe_json(text)
        items = obj.get("answers") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            return None
        ans: list[dict] = []
        seen: set[str] = set()
        for x in items:
            if not isinstance(x, dict):
                continue
            lab = norm_label(x.get("label"), active_slate)
            if lab is None or lab not in active_set or lab in seen:
                continue
            seen.add(lab)
            rat = x.get("rationale")
            ans.append({"label": lab, "rationale": rat.strip() if isinstance(rat, str) else ""})
        if len(active_slate) == 1:
            if len(ans) < 1:
                return None
            ans = ans[:1]
        else:
            if len(items) != m or len(ans) != m:
                return None
        return {"label": ans[0]["label"], "rationale": ans[0]["rationale"], "answers": ans}

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        new_state = copy.deepcopy(state)
        labels = list(ctx.spec.get("labels") or [])
        current_slate = self._slate_for_round(new_state, ctx.spec, r)
        if not current_slate:
            return new_state
        k = int(new_state.get("k", self._effective_k(ctx.spec)))
        cur_set = set(current_slate)

        ballots: list[list[str]] = []
        round_endorsements: dict[str, dict] = {}
        for a in ctx.agents:
            res = results.get(a)
            if not res or res.get("failed"):
                continue
            b = _extract_ballot(res, labels, allowed=cur_set)
            if not b:
                continue
            ballots.append(b)
            # Capture per-rank rationales for next round's count-free slate view.
            ans_list = res.get("answers") if isinstance(res.get("answers"), list) else []
            rat_by_lab = {}
            for x in ans_list:
                if isinstance(x, dict):
                    lx = norm_label(x.get("label"), labels)
                    if lx is not None:
                        rat_by_lab[lx] = (x.get("rationale") or "").strip()
            if not rat_by_lab and "label" in res:
                lx = norm_label(res.get("label"), labels)
                if lx is not None:
                    rat_by_lab[lx] = (res.get("rationale") or "").strip()
            for idx, lab in enumerate(b):
                entry = round_endorsements.setdefault(lab, {
                    "label": lab,
                    "endorsements": [],
                    "ranks": [],
                })
                entry["ranks"].append(idx + 1)
                entry["endorsements"].append({
                    "agent": a,
                    "rank": idx + 1,
                    "rationale": rat_by_lab.get(lab, ""),
                })

        scores = _borda_scores(ballots, k, slate=current_slate) if ballots else {}
        new_state.setdefault("borda_history", {})[str(r)] = scores
        new_state.setdefault("endorsements_by_round", {})[str(r)] = round_endorsements

        # Update IRV trace snapshot for the latest round with valid ballots.
        if ballots:
            _, _, irv_trace, _ = _run_irv(ballots, scores, labels, ctx.run_id)
            new_state["irv_trace"] = irv_trace

        # Funnel active slate for round r + 1 (drop unsupported 0-score options first, respect min_keep & cap).
        next_r = r + 1
        funnel = bool(new_state.get("funnel", self._funnel_enabled()))
        cap = self._funnel_cap(next_r, len(labels))
        min_keep = min(2, len(current_slate))
        if not ballots or not funnel or len(current_slate) <= cap:
            next_slate = list(current_slate)
        else:
            order_idx = {lab: i for i, lab in enumerate(labels)}
            supported = [lab for lab in current_slate if scores.get(lab, 0) > 0]
            cand_pool = supported if len(supported) >= min_keep else list(current_slate)
            if len(cand_pool) <= cap:
                next_slate = sorted(cand_pool, key=lambda lab: order_idx.get(lab, len(labels)))
            else:
                ranked = sorted(
                    cand_pool,
                    key=lambda lab: (-scores.get(lab, 0), order_idx.get(lab, len(labels))),
                )
                cutoff_score = scores.get(ranked[cap - 1], 0)
                tied_set = [lab for lab in cand_pool if scores.get(lab, 0) >= cutoff_score]
                hard_cap = cap + 1
                if len(tied_set) > hard_cap:
                    rng_cut = seeded_rng(ctx.run_id, "rb_funnel_cut", next_r)
                    jitter = {lab: rng_cut.random() for lab in sorted(cand_pool)}
                    tied_set = sorted(cand_pool, key=lambda lab: (-scores.get(lab, 0), -jitter[lab]))[:hard_cap]
                next_slate = sorted(tied_set, key=lambda lab: order_idx.get(lab, len(labels)))
        new_state.setdefault("active_slate_per_round", {})[str(next_r)] = next_slate
        return new_state

    def _compute_readout(self, state: dict, history: list[dict], cfg: dict, run_id: str) -> dict:
        spec = cfg.get("benchmark_spec") or {}
        labels = list(spec.get("labels") or [])
        nr = self.n_rounds(cfg)
        final_row = history[nr] if nr >= 1 and len(history) > nr else {}
        k = int(state.get("k", self._effective_k(spec)))
        agents = [f"a{i + 1}" for i in range(int(cfg["agents"]["n"]))]
        ballots: list[list[str]] = []
        for a in agents:
            b = _extract_ballot(final_row.get(a), labels)
            if b:
                ballots.append(b)
        if not ballots:
            return {
                "n_ballots": 0,
                "irv_winner": None,
                "irv_tied": [],
                "irv_trace": [],
                "irv_method": "no_valid_ballots",
                "borda_winner": None,
                "borda_tied": [],
                "borda_scores": {},
                "rank1_plurality": None,
                "mode_winner": None,
                "tied_finalists": [],
            }
        bscores = _borda_scores(ballots, k)
        order_idx = {lab: i for i, lab in enumerate(labels)}
        max_b = max(bscores.values())
        borda_tied = sorted(
            [lab for lab, sc in bscores.items() if sc == max_b],
            key=lambda x: order_idx.get(x, len(labels)),
        )
        borda_winner = borda_tied[0] if len(borda_tied) == 1 else None
        irv_winner, irv_tied, irv_trace, irv_method = _run_irv(ballots, bscores, labels, run_id)
        mode = str(state.get("readout_mode", self._readout_mode()))
        if mode == "borda":
            mode_winner = borda_winner
            tied_finalists = [] if borda_winner is not None else borda_tied
        else:
            mode_winner = irv_winner
            tied_finalists = [] if irv_winner is not None else irv_tied
        return {
            "n_ballots": len(ballots),
            "irv_winner": irv_winner,
            "irv_tied": irv_tied,
            "irv_trace": irv_trace,
            "irv_method": irv_method,
            "borda_winner": borda_winner,
            "borda_tied": borda_tied,
            "borda_scores": bscores,
            "rank1_plurality": _rank1_plurality(ballots),
            "mode_winner": mode_winner,
            "tied_finalists": tied_finalists,
        }

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        if state.get("abstained"):
            return "never"
        if "orchestrator_policy" in self.params:
            return str(self.params["orchestrator_policy"])
        readout = self._compute_readout(state, history, cfg, run_id=str(state.get("run_id", "")))
        # Return "always" (not "on_tie") when IRV/Borda tied, because rank-1 plurality may not be tied!
        if readout["n_ballots"] > 0 and readout["mode_winner"] is None and len(readout["tied_finalists"]) > 1:
            return "always"
        return "never"

    def readout_task(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        readout = self._compute_readout(state, history, ctx.cfg, ctx.run_id)
        finalists = readout["tied_finalists"]
        if len(finalists) > 1:
            order = list(finalists)
            seeded_rng(ctx.run_id, "rb_orch_view").shuffle(order)
            return render_subset(ctx, order, header="Tied finalist options:")
        return None

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        readout = self._compute_readout(state, history, ctx.cfg, ctx.run_id)
        finalists = readout["tied_finalists"]
        if len(finalists) > 1:
            return restricted_answer_fmt(ctx.spec, finalists)
        return None

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        readout = self._compute_readout(ctx.state, ctx.history, ctx.cfg, ctx.run_id)
        tied = readout["tied_finalists"]
        parsed = S.parse_answer(ctx.spec, text)
        if parsed is None:
            return None
        if tied and parsed.get("label") not in set(tied):
            return None
        return parsed

    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        readout = self._compute_readout(state, history, ctx.cfg, ctx.run_id)
        finalists = readout["tied_finalists"]
        if not finalists:
            return None
        nr = self.n_rounds(ctx.cfg)
        final_row = history[nr] if nr >= 1 and len(history) > nr else {}
        rats_by_lab: dict[str, list[str]] = {lab: [] for lab in finalists}
        seen_by_lab: dict[str, set[str]] = {lab: set() for lab in finalists}
        for a in ctx.agents:
            ans = final_row.get(a)
            if not ans or ans.get("failed"):
                continue
            items = ans.get("answers") if isinstance(ans.get("answers"), list) else []
            for x in items:
                if not isinstance(x, dict):
                    continue
                lab = norm_label(x.get("label"), finalists)
                rat = (x.get("rationale") or "").strip()
                if lab in rats_by_lab and rat:
                    norm_r = rat.lower()
                    if norm_r not in seen_by_lab[lab]:
                        seen_by_lab[lab].add(norm_r)
                        rats_by_lab[lab].append(rat)
            if not items and "label" in ans:
                lab = norm_label(ans.get("label"), finalists)
                rat = (ans.get("rationale") or "").strip()
                if lab in rats_by_lab and rat and rat.lower() not in seen_by_lab[lab]:
                    seen_by_lab[lab].add(rat.lower())
                    rats_by_lab[lab].append(rat)
        order = list(finalists)
        seeded_rng(ctx.run_id, "rb_orch_view").shuffle(order)
        lines = ["The following finalists are tied after ranked-choice tabulation (choose one):"]
        for lab in order:
            opt_txt = option_text(ctx, lab)
            rats = list(rats_by_lab[lab])
            seeded_rng(ctx.run_id, "rb_orch_rats", lab).shuffle(rats)
            if rats:
                rat_block = "; ".join(f'"{r}"' for r in rats[:3])
                lines.append(f"  - {opt_txt}: {rat_block}")
            else:
                lines.append(f"  - {opt_txt}: (no rationale provided)")
        return "\n".join(lines)

    def decide(self, state: dict, history: list[dict], orch: dict | None, ctx: RoundCtx) -> dict | None:
        if state.get("abstained"):
            return {
                "failed": True,
                "reason": "no_r0_candidates",
                "readout_mode": str(state.get("readout_mode", self._readout_mode())),
                "irv_winner": None,
                "borda_winner": None,
                "rank1_plurality": None,
                "irv_trace": [],
                "borda_scores": {},
            }
        readout = self._compute_readout(state, history, ctx.cfg, ctx.run_id)
        if readout["n_ballots"] == 0:
            return {
                "failed": True,
                "reason": "no_valid_ballots",
                "readout_mode": str(state.get("readout_mode", self._readout_mode())),
                "irv_winner": None,
                "borda_winner": None,
                "rank1_plurality": None,
                "irv_trace": [],
                "borda_scores": {},
            }
        mode = str(state.get("readout_mode", self._readout_mode()))
        if readout["mode_winner"] is not None:
            final_label = readout["mode_winner"]
            method = "borda" if mode == "borda" else readout["irv_method"]
        else:
            tied = readout["tied_finalists"]
            orch_lab = (orch or {}).get("label") if orch and not orch.get("failed") else None
            if orch_lab is not None and orch_lab in tied:
                final_label = orch_lab
                method = f"{mode}_orch"
            else:
                final_label = seeded_rng(ctx.run_id, "rb_final_tie", mode).choice(sorted(tied))
                method = f"{mode}_seeded_tiebreak"
        return {
            "label": final_label,
            "rationale": f"readout={mode} method={method}",
            "readout_mode": mode,
            "method": method,
            "irv_winner": readout["irv_winner"],
            "irv_tied": readout["irv_tied"],
            "irv_trace": readout["irv_trace"],
            "borda_winner": readout["borda_winner"],
            "borda_tied": readout["borda_tied"],
            "borda_scores": readout["borda_scores"],
            "rank1_plurality": readout["rank1_plurality"],
            "tied_finalists": readout["tied_finalists"],
            "n_ballots": readout["n_ballots"],
        }

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        cap = _FUNNEL_CAPS.get(r, 2) + 1 if self._funnel_enabled() and r > 1 else 10
        return 300 + min(cap, 10) * 110
