"""Protocol 9: The Pairwise Tournament (`pairwise_tournament`).

Swapped-order 1-vs-1 matches with zero vote counts shown.
- K == 0: abstains cleanly.
- K == 1: 4-agent nomination of a rival challenger != c_1, then 2-option match.
- K in {2, 3, 4}: full Round-Robin (2 swapped-order judges/pair in R1; split-pair tiebreaks in R2).
- K >= 5: Swiss-to-Finals bracket (R1 Swiss pairs with odd-K bye = 1.0 pt; R2 top-4 semifinals; R3 championship final).
Final readout supports `readout_mode="finals"` (default, R3 vote_then_judge with points fallback) or `"points"`.
"""
import copy
from collections import Counter

from ...mas import Call, sys_user
from .. import spec as S
from ..aggregate import decide as agg_decide
from .base import Protocol, RoundCtx, unique_candidates
from .helpers import (
    dedup_rationales,
    norm_label,
    option_text,
    parse_label_in,
    render_subset,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
    short_text,
)
from .registry import register

_PT_SYSTEM = (
    "You are an impartial medical judge comparing two candidate answers strictly on how well each fits the patient case. "
    "Ignore option position and never speculate about votes or popularity."
)


def _subphase_of(phase: str) -> str:
    parts = phase.split(":", 2)
    return parts[2] if len(parts) == 3 else ""


@register("pairwise_tournament")
class PairwiseTournamentProtocol(Protocol):
    """Protocol 9: Swapped-order 1-vs-1 Pairwise Tournament (Round-Robin for K<=4, Swiss for K>=5)."""

    default_orchestrator_policy = "on_tie"
    may_require_orchestrator = True

    def _readout_mode(self) -> str:
        return str(self.params.get("readout_mode", "finals"))

    def _max_rematch_judges(self) -> int:
        return int(self.params.get("max_rematch_judges", 2))

    def n_rounds(self, cfg: dict) -> int:
        return int(self.params.get("rounds", 3))

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        if state.get("abstained") or state.get("mode") == "empty" or len(state.get("finalists") or []) < 2:
            return "never"
        if "orchestrator_policy" in self.params:
            return str(self.params["orchestrator_policy"])
        return "on_tie"

    def readout_task(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        finalists = list(state.get("finalists") or [])
        if len(finalists) >= 2:
            return render_subset(ctx, finalists[:2], header="Championship Finalists (choose one):")
        return None

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        finalists = list(state.get("finalists") or [])
        if len(finalists) >= 2:
            return restricted_answer_fmt(ctx.spec, finalists[:2])
        return None

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        if self.n_rounds(cfg) != 3:
            raise ValueError(f"protocol {self.id}: pairwise_tournament requires rounds == 3")
        if self._readout_mode() not in ("finals", "points"):
            raise ValueError(f"protocol {self.id}: readout_mode must be 'finals' or 'points'")
        if self._max_rematch_judges() < 1:
            raise ValueError(f"protocol {self.id}: max_rematch_judges must be >= 1")

    def subphases(self, r: int, cfg: dict) -> list[str]:
        return {1: ["nominate", "m1"], 2: ["m2"], 3: [""]}.get(r, [""])

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        pool_map = unique_candidates(r0)
        rationales = {
            opt: short_text(dedup_rationales(pool_map[opt], run_id, "pt_seed", neutralize=True, ignore_rank=True), 320)
            for opt in sorted(pool_map)
        }
        pool = list(sorted(pool_map))
        seeded_rng(run_id, "pt_pool_shuffle").shuffle(pool)
        k = len(pool)

        schedule_r1 = []
        byes_r1 = []
        if k == 0:
            mode = "empty"
        elif k == 1:
            mode = "k1"
        elif k <= 4:
            mode = "round_robin"
            pairs = [(pool[i], pool[j]) for i in range(k) for j in range(i + 1, k)]
            seeded_rng(run_id, "pt_rr_sched").shuffle(pairs)
            for idx, (a, b) in enumerate(pairs):
                schedule_r1.append({"pair_id": f"p{idx}", "a": a, "b": b})
        else:
            mode = "swiss"
            pair_list = list(pool)
            for idx in range(0, len(pair_list) - 1, 2):
                schedule_r1.append({"pair_id": f"p{idx // 2}", "a": pair_list[idx], "b": pair_list[idx + 1]})
            if len(pair_list) % 2 == 1:
                byes_r1.append(pair_list[-1])

        return {
            "k_init": k,
            "pool": pool,
            "rationales": rationales,
            "mode": mode,
            "nominations": {},
            "challenger": None,
            "schedule_r1": schedule_r1,
            "byes_r1": byes_r1,
            "schedule_r2": [],
            "matches": [],
            "points": {opt: 0.0 for opt in pool},
            "r1_pair_results": {},
            "findings": {opt: [] for opt in pool},
            "semifinal_winners": [],
            "finalists": [],
            "swap_pairs_total": 0,
            "swap_pairs_agreed": 0,
            "swap_agreement_rate": None,
            "abstained": k == 0,
        }

    # ------------------------------------------------------------ prompt helpers
    def _match_user(
        self,
        ctx: RoundCtx,
        first: str,
        second: str,
        rationales: dict[str, str],
        extra_notes: dict[str, list[str]] | None = None,
        intro: str = "Compare these two candidate options and pick the one that best fits the patient case.",
    ) -> str:
        body = render_subset(ctx, [first, second], header="Compare these two candidate options:")
        blocks = []
        for opt in (first, second):
            rat = rationales.get(opt) or "(no rationale provided)"
            b = f"  Option {opt} summary: {rat}"
            if extra_notes and extra_notes.get(opt):
                notes = " | ".join(extra_notes[opt][:2])
                b += f"\n    Prior deciding finding for {opt}: {notes}"
            blocks.append(b)
        return (
            f"{body}\n\n"
            f"{intro}\n\n"
            + "\n".join(blocks)
            + "\n\nReply with JSON only:\n"
            f'{{"winner": "<{first} or {second}>", "deciding_finding": "<verbatim clue, <=40 words>", "margin": "clear|narrow"}}'
        )

    def _top_findings(self, state: dict, opt: str, limit: int = 1) -> list[str]:
        fs = [f for f in (state.get("findings") or {}).get(opt, []) if f]
        return fs[:limit]

    # ------------------------------------------------------------ calls
    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        t = r + 1
        phase = f"rev:{self.id}" if not subphase else f"rev:{self.id}:{subphase}"
        st = ctx.state
        if st.get("mode") == "empty" or not st.get("pool"):
            return []

        if subphase == "nominate":
            if st.get("k_init") != 1:
                return []
            c1 = st["pool"][0]
            allowed = [lab for lab in (ctx.spec.get("labels") or []) if lab != c1]
            if not allowed:
                return []
            user = (
                f"{ctx.task}\n\n"
                f"Candidate {option_text(ctx, c1)} has been proposed for this case. "
                "Nominate the single strongest rival option different from it so the two can be compared head-to-head.\n\n"
                f"{restricted_answer_fmt(ctx.spec, allowed)}"
            )
            return [
                Call(
                    ctx.run_id, t, phase, a, sys_user(_PT_SYSTEM, user),
                    info={"round": r, "protocol": self.id, "subphase": "nominate", "model_slot": "base", "exclude": c1},
                )
                for a in ctx.agents
            ]

        if subphase == "m1":
            sched = st.get("schedule_r1") or []
            if not sched:
                return []
            cs = []
            rat = st.get("rationales") or {}
            for pair in sched:
                pid, a, b = pair["pair_id"], pair["a"], pair["b"]
                for j, (first, second) in enumerate(((a, b), (b, a))):
                    cid = f"m1_{pid}_j{j}"
                    user = self._match_user(ctx, first, second, rat)
                    cs.append(Call(
                        ctx.run_id, t, phase, cid, sys_user(_PT_SYSTEM, user),
                        info={
                            "round": r,
                            "protocol": self.id,
                            "subphase": "m1",
                            "model_slot": "base",
                            "pair_id": pid,
                            "order": [first, second],
                        },
                    ))
            return cs

        if subphase == "m2":
            sched = st.get("schedule_r2") or []
            if not sched:
                return []
            cs = []
            rat = st.get("rationales") or {}
            for item in sched:
                pid, a, b = item["pair_id"], item["a"], item["b"]
                kind = item.get("kind", "rematch")
                n_judges = int(item.get("n_judges", 2))
                rng = seeded_rng(ctx.run_id, "pt_m2_flip", pid)
                flip = rng.random() < 0.5
                base_pair = (b, a) if flip else (a, b)
                extra = item.get("prior_findings") if kind == "rematch" else None
                intro = (
                    "Tiebreak rematch: earlier judges split on these two options. "
                    "Review both deciding findings and decide which option actually fits the case better."
                    if kind == "rematch"
                    else "Semifinal match: compare these two candidate options and pick the better fit."
                )
                for j in range(n_judges):
                    first, second = base_pair if (j % 2 == 0) else (base_pair[1], base_pair[0])
                    cid = f"m2_{pid}_j{j}"
                    user = self._match_user(ctx, first, second, rat, extra_notes=extra, intro=intro)
                    cs.append(Call(
                        ctx.run_id, t, phase, cid, sys_user(_PT_SYSTEM, user),
                        info={
                            "round": r,
                            "protocol": self.id,
                            "subphase": "m2",
                            "model_slot": "base",
                            "pair_id": pid,
                            "kind": kind,
                            "order": [first, second],
                        },
                    ))
            return cs

        # subphase == "" (Round 3 Championship Final)
        finalists = st.get("finalists") or []
        if len(finalists) < 2:
            return []
        f1, f2 = finalists[0], finalists[1]
        rat = st.get("rationales") or {}
        agents = list(ctx.agents)
        rng = seeded_rng(ctx.run_id, "pt_final_order")
        shuffled = list(agents)
        rng.shuffle(shuffled)
        first_half = set(shuffled[: (len(agents) + 1) // 2])
        cs = []
        for a in agents:
            first, second = (f1, f2) if a in first_half else (f2, f1)
            body = render_subset(ctx, [first, second], header="Compare these two candidate options:")
            notes = []
            for opt in (first, second):
                r_txt = rat.get(opt) or "(no rationale provided)"
                top_f = self._top_findings(st, opt, limit=1)
                line = f"  Option {opt} summary: {r_txt}"
                if top_f:
                    line += f"\n    Top deciding finding for {opt}: {top_f[0]}"
                notes.append(line)
            user = (
                f"{body}\n\n"
                "CHAMPIONSHIP FINAL — Choose the single better option between these two finalists.\n\n"
                + "\n".join(notes)
                + f"\n\n{restricted_answer_fmt(ctx.spec, [first, second])}"
            )
            cs.append(Call(
                ctx.run_id, t, phase, a, sys_user(_PT_SYSTEM, user),
                info={"round": r, "protocol": self.id, "order": [first, second]},
            ))
        return cs

    # ------------------------------------------------------------ parsing
    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        sub = _subphase_of(call.phase)
        labels = ctx.spec.get("labels") or []
        info = call.info or {}

        if sub == "nominate":
            c1 = info.get("exclude")
            if c1 is None and (ctx.state.get("pool") or []):
                c1 = ctx.state["pool"][0]
            allowed = [lab for lab in labels if lab != c1]
            return parse_label_in(text, ctx.spec, allowed=allowed) if allowed else None

        if sub in ("m1", "m2"):
            order = info.get("order")
            if not (isinstance(order, (list, tuple)) and len(order) == 2):
                return None
            allowed = {order[0], order[1]}
            obj = safe_json(text)
            if not isinstance(obj, dict):
                return None
            winner = norm_label(obj.get("winner"), labels)
            if winner not in allowed:
                return None
            margin_raw = str(obj.get("margin") or "").strip().lower()
            margin = margin_raw if margin_raw in ("clear", "narrow") else "narrow"
            return {
                "winner": winner,
                "deciding_finding": short_text(obj.get("deciding_finding"), 320),
                "margin": margin,
            }

        # Championship Final: strictly restricted to finalists {F1, F2}.
        finalists = ctx.state.get("finalists") or []
        if len(finalists) == 2:
            return parse_label_in(text, ctx.spec, allowed=finalists)
        return S.parse_answer(ctx.spec, text)

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        finalists = ctx.state.get("finalists") or []
        if len(finalists) == 2:
            return parse_label_in(text, ctx.spec, allowed=finalists)
        return S.parse_answer(ctx.spec, text)

    # ------------------------------------------------------------ deterministic state transitions
    def _update_swap_rate(self, st: dict) -> None:
        tot = int(st.get("swap_pairs_total") or 0)
        agr = int(st.get("swap_pairs_agreed") or 0)
        st["swap_agreement_rate"] = round(agr / tot, 4) if tot > 0 else None

    def _rank_pool(self, st: dict, run_id: str, tag: str) -> list[str]:
        pool = list(st.get("pool") or [])
        pts = st.get("points") or {}
        rng = seeded_rng(run_id, "pt_rank", tag)
        jitter = {opt: rng.random() for opt in sorted(pool)}
        return sorted(pool, key=lambda o: (float(pts.get(o, 0.0)), jitter[o]), reverse=True)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        st = copy.deepcopy(state)
        if st.get("mode") == "empty":
            return st

        if subphase == "nominate":
            if st.get("k_init") != 1:
                return st
            c1 = st["pool"][0]
            labels = ctx.spec.get("labels") or []
            noms = {}
            rats = {}
            for a in sorted((results or {}).keys()):
                res = results.get(a)
                if not res or res.get("failed"):
                    continue
                lab = norm_label(res.get("label"), labels)
                if lab and lab != c1:
                    noms[a] = lab
                    if res.get("rationale"):
                        rats.setdefault(lab, []).append(short_text(res["rationale"], 320))
            st["nominations"] = noms
            if noms:
                counts = Counter(noms.values())
                rng = seeded_rng(ctx.run_id, "pt_nom_tie")
                jitter = {opt: rng.random() for opt in sorted(counts)}
                challenger = max(counts, key=lambda o: (counts[o], jitter[o]))
            else:
                st["nomination_failed"] = True
                st["finalists"] = [c1]
                st["schedule_r1"] = []
                return st
            if challenger is None:
                return st
            st["challenger"] = challenger
            st["pool"].append(challenger)
            st["points"][challenger] = 0.0
            st["findings"][challenger] = []
            if rats.get(challenger):
                st["rationales"][challenger] = seeded_rng(ctx.run_id, "pt_nom_rat").choice(rats[challenger])
            else:
                st["rationales"][challenger] = "(nominated rival candidate)"
            pair = [c1, challenger]
            seeded_rng(ctx.run_id, "pt_k1_order").shuffle(pair)
            st["schedule_r1"] = [{"pair_id": "p0", "a": pair[0], "b": pair[1]}]
            return st

        if subphase == "m1":
            for opt in st.get("byes_r1") or []:
                st["points"][opt] = float(st["points"].get(opt, 0.0)) + 1.0
            for pair in st.get("schedule_r1") or []:
                pid, a, b = pair["pair_id"], pair["a"], pair["b"]
                winners = []
                findings_pair = {a: [], b: []}
                for j, (first, second) in enumerate(((a, b), (b, a))):
                    cid = f"m1_{pid}_j{j}"
                    res = (results or {}).get(cid)
                    w = res.get("winner") if (res and not res.get("failed")) else None
                    if w in (a, b):
                        df = res.get("deciding_finding") or ""
                        if df:
                            st["findings"].setdefault(w, []).append(df)
                            findings_pair[w].append(df)
                        winners.append(w)
                        st["matches"].append({
                            "round": r, "subphase": "m1", "pair_id": pid, "call_id": cid,
                            "shown_order": [first, second], "winner": w,
                            "deciding_finding": df, "margin": res.get("margin", "narrow"), "valid": True,
                        })
                    else:
                        st["matches"].append({
                            "round": r, "subphase": "m1", "pair_id": pid, "call_id": cid,
                            "shown_order": [first, second], "winner": None,
                            "deciding_finding": "", "margin": None, "valid": False,
                        })
                if len(winners) == 2:
                    st["swap_pairs_total"] += 1
                    if winners[0] == winners[1]:
                        st["swap_pairs_agreed"] += 1
                wa, wb = winners.count(a), winners.count(b)
                if wa > wb:
                    st["points"][a] = float(st["points"].get(a, 0.0)) + 1.0
                elif wb > wa:
                    st["points"][b] = float(st["points"].get(b, 0.0)) + 1.0
                elif wa == 1 and wb == 1:
                    st["points"][a] = float(st["points"].get(a, 0.0)) + 0.5
                    st["points"][b] = float(st["points"].get(b, 0.0)) + 0.5
                st["r1_pair_results"][pid] = {
                    "a": a, "b": b,
                    "wins_a": wa,
                    "wins_b": wb,
                    "findings": findings_pair,
                }
            self._update_swap_rate(st)

            # Build Round 2 schedule.
            if st.get("mode") in ("k1", "round_robin"):
                rematches = []
                max_rj = self._max_rematch_judges()
                for pair in st.get("schedule_r1") or []:
                    pid = pair["pair_id"]
                    pr = st["r1_pair_results"].get(pid) or {}
                    if pr.get("wins_a") == 1 and pr.get("wins_b") == 1:
                        rematches.append({
                            "pair_id": pid,
                            "a": pr["a"],
                            "b": pr["b"],
                            "kind": "rematch",
                            "n_judges": max_rj,
                            "prior_findings": pr.get("findings") or {},
                        })
                st["schedule_r2"] = rematches
            else:  # swiss
                ranked = self._rank_pool(st, ctx.run_id, "r1_swiss")
                top4 = ranked[:4]
                if len(top4) >= 4:
                    st["schedule_r2"] = [
                        {"pair_id": "sf0", "a": top4[0], "b": top4[3], "kind": "semifinal", "n_judges": 2},
                        {"pair_id": "sf1", "a": top4[1], "b": top4[2], "kind": "semifinal", "n_judges": 2},
                    ]
                elif len(top4) >= 2:
                    st["schedule_r2"] = [
                        {"pair_id": "sf0", "a": top4[0], "b": top4[1], "kind": "semifinal", "n_judges": 2},
                    ]
            return st

        if subphase == "m2":
            sf_winners = []
            for item in st.get("schedule_r2") or []:
                pid, a, b = item["pair_id"], item["a"], item["b"]
                kind = item.get("kind", "rematch")
                n_judges = int(item.get("n_judges", 2))
                pt_inc = 0.5 if kind == "semifinal" else (0.5 / max(1, n_judges))
                rng = seeded_rng(ctx.run_id, "pt_m2_flip", pid)
                flip = rng.random() < 0.5
                base_pair = (b, a) if flip else (a, b)
                valid_by_j = []
                wins_a, wins_b = 0, 0
                for j in range(n_judges):
                    first, second = base_pair if (j % 2 == 0) else (base_pair[1], base_pair[0])
                    cid = f"m2_{pid}_j{j}"
                    res = (results or {}).get(cid)
                    w = res.get("winner") if (res and not res.get("failed")) else None
                    if w in (a, b):
                        df = res.get("deciding_finding") or ""
                        if df:
                            st["findings"].setdefault(w, []).append(df)
                        if w == a:
                            wins_a += 1
                        else:
                            wins_b += 1
                        valid_by_j.append(w)
                        st["matches"].append({
                            "round": r, "subphase": "m2", "pair_id": pid, "call_id": cid,
                            "kind": kind, "shown_order": [first, second], "winner": w,
                            "deciding_finding": df, "margin": res.get("margin", "narrow"), "valid": True,
                        })
                    else:
                        valid_by_j.append(None)
                        st["matches"].append({
                            "round": r, "subphase": "m2", "pair_id": pid, "call_id": cid,
                            "kind": kind, "shown_order": [first, second], "winner": None,
                            "deciding_finding": "", "margin": None, "valid": False,
                        })
                if kind == "rematch":
                    if wins_a > wins_b:
                        st["points"][a] = float(st["points"].get(a, 0.0)) + 0.5
                        st["points"][b] = max(0.0, float(st["points"].get(b, 0.0)) - 0.5)
                    elif wins_b > wins_a:
                        st["points"][b] = float(st["points"].get(b, 0.0)) + 0.5
                        st["points"][a] = max(0.0, float(st["points"].get(a, 0.0)) - 0.5)
                else:
                    if wins_a > wins_b:
                        st["points"][a] = float(st["points"].get(a, 0.0)) + 1.0
                    elif wins_b > wins_a:
                        st["points"][b] = float(st["points"].get(b, 0.0)) + 1.0
                    elif wins_a == wins_b and wins_a > 0:
                        st["points"][a] = float(st["points"].get(a, 0.0)) + 0.5
                        st["points"][b] = float(st["points"].get(b, 0.0)) + 0.5
                # Count swapped-order pairs (0,1), (2,3), ...
                for j in range(0, n_judges - 1, 2):
                    w0, w1 = valid_by_j[j], valid_by_j[j + 1]
                    if w0 is not None and w1 is not None:
                        st["swap_pairs_total"] += 1
                        if w0 == w1:
                            st["swap_pairs_agreed"] += 1
                if kind == "semifinal":
                    if wins_a > wins_b:
                        sf_winners.append(a)
                    elif wins_b > wins_a:
                        sf_winners.append(b)
                    else:
                        tie_rng = seeded_rng(ctx.run_id, "pt_sf_tie", pid)
                        pa, pb = float(st["points"].get(a, 0.0)), float(st["points"].get(b, 0.0))
                        if pa != pb:
                            sf_winners.append(a if pa > pb else b)
                        else:
                            sf_winners.append(tie_rng.choice([a, b]))
            self._update_swap_rate(st)
            st["semifinal_winners"] = sf_winners

            # Choose Championship Finalists [F1, F2].
            if st.get("mode") == "swiss" and len(sf_winners) == 2:
                finalists = list(sf_winners)
            elif len(st.get("pool") or []) == 2:
                finalists = list(st["pool"])
            else:
                finalists = self._rank_pool(st, ctx.run_id, "finalists")[:2]
            seeded_rng(ctx.run_id, "pt_finalists_order").shuffle(finalists)
            st["finalists"] = finalists
            return st

        return st

    # ------------------------------------------------------------ readout & decision
    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        finalists = state.get("finalists") or []
        if len(finalists) < 2:
            return None
        rat = state.get("rationales") or {}
        lines = ["Championship Finalists (no vote counts or points shown):"]
        for opt in finalists:
            line = f"  {option_text(ctx, opt)} — Summary: {rat.get(opt) or '(no rationale)'}"
            top_f = self._top_findings(state, opt, limit=2)
            if top_f:
                line += "\n    Deciding findings: " + " | ".join(top_f)
            lines.append(line)
        return "\n".join(lines)

    def decide(self, state: dict, history: list[dict], orch: dict | None, ctx: RoundCtx) -> dict | None:
        mode = self._readout_mode()
        pool = state.get("pool") or []
        finalists = list(state.get("finalists") or [])
        pts = {k: round(float(v), 4) for k, v in (state.get("points") or {}).items()}
        swap_rate = state.get("swap_agreement_rate")

        if not pool or state.get("mode") == "empty":
            return {
                "failed": True,
                "reason": "no_r0_candidates",
                "points": pts,
                "finalists": finalists,
                "swap_agreement_rate": swap_rate,
                "readout_mode": mode,
            }

        if state.get("nomination_failed") and len(pool) == 1:
            return {
                "label": pool[0],
                "source": "k1_nomination_failed_passthrough",
                "points": pts,
                "finalists": finalists,
                "swap_agreement_rate": swap_rate,
                "readout_mode": mode,
            }

        valid_match_judgments = sum(1 for m in (state.get("matches") or []) if m.get("valid"))
        finals_winner = None
        valid_finals_votes = 0
        if len(history) > 3 and isinstance(history[3], dict):
            row = [history[3].get(a) for a in ctx.agents]
            valid_finals_votes = sum(
                1 for x in row if isinstance(x, dict) and not x.get("failed") and x.get("label") in set(finalists or pool)
            )
            fw = agg_decide("vote_then_judge", row, ctx.spec, orch=orch)
            if fw is not None and (not finalists or fw in finalists):
                finals_winner = fw

        if valid_match_judgments == 0 and valid_finals_votes == 0:
            return {
                "failed": True,
                "reason": "no_valid_judgments",
                "points": pts,
                "finalists": finalists,
                "swap_agreement_rate": swap_rate,
                "readout_mode": mode,
            }

        ranked = self._rank_pool(state, ctx.run_id, "points_decision")
        points_winner = ranked[0]

        if mode == "points":
            if valid_match_judgments == 0:
                return {
                    "failed": True,
                    "reason": "no_valid_match_judgments",
                    "points": pts,
                    "finalists": finalists,
                    "swap_agreement_rate": swap_rate,
                    "readout_mode": mode,
                }
            winner, source = points_winner, "points"
        elif finals_winner is not None:
            winner, source = finals_winner, "finals"
        elif finalists and valid_match_judgments > 0:
            rng_f = seeded_rng(ctx.run_id, "pt_finalist_fallback")
            jitter = {f: rng_f.random() for f in sorted(finalists)}
            winner = max(finalists, key=lambda f: (pts.get(f, 0.0), jitter[f]))
            source = "finalists_points_fallback"
        else:
            return {
                "failed": True,
                "reason": "finals_unanswered",
                "points": pts,
                "finalists": finalists,
                "swap_agreement_rate": swap_rate,
                "readout_mode": mode,
            }

        return {
            "label": winner,
            "source": source,
            "points": pts,
            "finalists": finalists,
            "swap_agreement_rate": swap_rate,
            "finals_winner": finals_winner,
            "points_winner": points_winner,
            "valid_match_judgments": valid_match_judgments,
            "readout_mode": mode,
        }

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        return 320 + (220 if r == 3 else 0)
