"""Protocol 7: The Evidence Board (`evidence_board`).

Option-indexed Pro/Con whiteboard with hard column caps, zero authorship/vote counts, anti-volume merge
(max 1 new bullet per column/side per round), optional rank tags, deterministic or clerk deduplication,
challenge vetting (STANDS / FALLS -> [CONTESTED/WEAKENED], never erased), and final private vote.
"""
import copy
import math

from ...mas import Call, sys_user
from .. import spec as S
from .base import Protocol, RoundCtx, unique_candidates
from .helpers import (
    dedup_rationales,
    jaccard_tokens,
    norm_label,
    option_text,
    parse_label_in,
    rank_tag,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
    short_text,
    tied_leaders,
)
from .registry import register

_EB_SYSTEM = (
    "You are a physician collaborating on a clinical evidence board. "
    "Evaluate strictly from the patient case and medical facts. "
    "Never speculate about peer votes, popularity, or who wrote any entry."
)

_EB_CLERK_SYSTEM = (
    "You are a neutral medical evidence-board clerk. "
    "Merge and deduplicate proposed bullets cleanly without inventing facts, dropping case-specific details, "
    "or favoring any option."
)


def _subphase_of(phase: str) -> str:
    parts = phase.split(":", 2)
    return parts[2] if len(parts) == 3 else ""


def _binary_rank_tag(entry: dict) -> str:
    rt = rank_tag(entry)
    if rt == "primary & secondary":
        return "both"
    if rt in ("primary", "secondary"):
        return rt
    return "candidate"


@register("evidence_board")
class EvidenceBoardProtocol(Protocol):
    """Protocol 7: Option-indexed Pro/Con Evidence Board with column caps and challenge vetting."""

    default_orchestrator_policy = "on_tie"

    def _max_per_col(self) -> int:
        return int(self.params.get("max_per_col", 3))

    def _reveal_rank_tags(self) -> bool:
        return bool(self.params.get("reveal_rank_tags", False))

    def _merge_mode(self) -> str:
        return str(self.params.get("merge_mode", "deterministic"))

    def _dedup_threshold(self) -> float:
        return float(self.params.get("dedup_threshold", 0.65))

    def n_rounds(self, cfg: dict) -> int:
        return int(self.params.get("rounds", 5))

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        if self.n_rounds(cfg) != 5:
            raise ValueError(f"protocol {self.id}: evidence_board requires rounds == 5")
        if self._max_per_col() < 1:
            raise ValueError(f"protocol {self.id}: max_per_col must be >= 1")
        if self._merge_mode() not in ("deterministic", "clerk"):
            raise ValueError(f"protocol {self.id}: merge_mode must be 'deterministic' or 'clerk'")
        dt = self._dedup_threshold()
        if not (0.0 < dt <= 1.0):
            raise ValueError(f"protocol {self.id}: dedup_threshold must be in (0, 1]")

    def subphases(self, r: int, cfg: dict) -> list[str]:
        if r in (1, 2, 3):
            return ["post", "clerk"] if self._merge_mode() == "clerk" else ["post"]
        if r == 4:
            return ["vet"]
        return [""]

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        pool = unique_candidates(r0)
        columns = {}
        next_id = {}
        ignore_rk = not self._reveal_rank_tags()
        for opt in sorted(pool):
            entry = pool[opt]
            seed_rat = short_text(
                dedup_rationales(entry, run_id, "eb_seed", neutralize=True, ignore_rank=ignore_rk), 320
            )
            columns[opt] = {
                "option": opt,
                "rank_tag": _binary_rank_tag(entry),
                "for": [
                    {
                        "id": f"{opt}-F1",
                        "text": seed_rat or "(no rationale provided)",
                        "challenge": None,
                        "vet": None,
                    }
                ],
                "against": [],
            }
            next_id[opt] = {"F": 2, "A": 1}
        return {
            "k_init": len(columns),
            "columns": columns,
            "next_id": next_id,
            "pending_posts": {},
            "merge_log": [],
            "vet_summary": {},
            "abstained": len(columns) == 0,
        }

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        return str(self.params.get("orchestrator_policy", "on_tie"))

    # ------------------------------------------------------------ rendering
    def _render_board(self, state: dict, ctx: RoundCtx, rng, *, show_vet: bool = True) -> str:
        cols = state.get("columns") or {}
        if not cols:
            return "(empty board)"
        opts = sorted(cols.keys())
        rng.shuffle(opts)
        reveal = self._reveal_rank_tags()
        blocks = []
        for opt in opts:
            col = cols[opt]
            header = f"### {option_text(ctx, opt)}"
            if reveal and col.get("rank_tag") in ("primary", "secondary", "both"):
                header += f" [{col['rank_tag']}]"
            lines = [header]
            for side in ("for", "against"):
                lines.append(f"  {side.upper()}:")
                items = col.get(side) or []
                if not items:
                    lines.append("    (none yet)")
                    continue
                for e in items:
                    line = f"    - [{e['id']}] {e['text']}"
                    vet = e.get("vet") if show_vet else None
                    if isinstance(vet, dict):
                        vstat = vet.get("status")
                        if vstat == "CONTESTED/WEAKENED":
                            cn = vet.get("counter_note") or ""
                            line += f" [CONTESTED/WEAKENED — Counter-note: {cn}]"
                        elif vstat == "STANDS":
                            line += " [VETTED: STANDS]"
                        elif vstat == "INCONCLUSIVE":
                            line += " [VETTED: INCONCLUSIVE]"
                        elif vstat == "UNREVIEWED":
                            line += " [UNREVIEWED]"
                    lines.append(line)
                    ch = e.get("challenge")
                    if isinstance(ch, dict) and ch.get("text"):
                        lines.append(f"        * CHALLENGE: {ch['text']}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def _challenged_entries(self, state: dict) -> list[dict]:
        out = []
        for opt in sorted((state.get("columns") or {}).keys()):
            col = state["columns"][opt]
            for side in ("for", "against"):
                for e in col.get(side) or []:
                    if isinstance(e.get("challenge"), dict) and e["challenge"].get("text"):
                        out.append({
                            "id": e["id"],
                            "option": opt,
                            "side": side,
                            "text": e["text"],
                            "challenge_text": e["challenge"]["text"],
                        })
        return out

    def _all_entry_map(self, state: dict) -> dict[str, dict]:
        m = {}
        for col in (state.get("columns") or {}).values():
            for side in ("for", "against"):
                for e in col.get(side) or []:
                    m[e["id"]] = e
        return m

    # ------------------------------------------------------------ calls
    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        t = r + 1
        phase = f"rev:{self.id}" if not subphase else f"rev:{self.id}:{subphase}"
        st = ctx.state
        if not (st.get("columns") or {}):
            return []

        if subphase == "post":
            allow_open = st.get("k_init") == 1 and r == 1
            open_note = (
                "\nNote: Only one candidate column is currently on the board. "
                "You may open 1 new column by proposing a FOR or AGAINST entry for any other option from the case."
                if allow_open else ""
            )
            board_opts = sorted((st.get("columns") or {}).keys())
            allowed_post_opts = list(ctx.spec.get("labels") or []) if allow_open else (board_opts or list(ctx.spec.get("labels") or []))
            labels_str = ", ".join(allowed_post_opts)
            cs = []
            for a in ctx.agents:
                rng = seeded_rng(ctx.run_id, "eb_post_view", r, a)
                board = self._render_board(st, ctx, rng, show_vet=False)
                user = (
                    f"{ctx.task}\n\n"
                    f"ROUND {r} — EVIDENCE BOARD (columns shuffled; no authorship or counts shown):\n\n"
                    f"{board}\n\n"
                    "Contribute to the board:\n"
                    "- `for`: 1 case-cited argument supporting one candidate option (<=25 words), or null.\n"
                    "- `against`: 1 case-cited argument against a different candidate option (<=25 words), or null.\n"
                    "- `challenge`: optionally challenge 1 existing unchallenged entry by its ID (<=25 words), or null."
                    f"{open_note}\n\n"
                    "Reply with JSON only:\n"
                    '{"for": {"option": "<one of ' + labels_str + '>", "text": "<=25 words"} | null, '
                    '"against": {"option": "<one of ' + labels_str + '>", "text": "<=25 words"} | null, '
                    '"challenge": {"target_id": "<entry id>", "text": "<=25 words"} | null}'
                )
                cs.append(Call(
                    ctx.run_id, t, phase, a, sys_user(_EB_SYSTEM, user),
                    info={"round": r, "protocol": self.id, "subphase": "post"},
                ))
            return cs

        if subphase == "clerk":
            pending = st.get("pending_posts") or {}
            if not pending:
                return []
            rng = seeded_rng(ctx.run_id, "eb_clerk", r)
            board = self._render_board(st, ctx, rng, show_vet=False)
            for_items, against_items, chal_items = [], [], []
            for a in sorted(pending):
                p = pending[a]
                if not p or p.get("failed"):
                    continue
                if isinstance(p.get("for"), dict):
                    for_items.append(p["for"])
                if isinstance(p.get("against"), dict):
                    against_items.append(p["against"])
                if isinstance(p.get("challenge"), dict):
                    chal_items.append(p["challenge"])
            if not (for_items or against_items or chal_items):
                return []
            rng.shuffle(for_items)
            rng.shuffle(against_items)
            rng.shuffle(chal_items)

            def _fmt_props(items, key="option"):
                if not items:
                    return "  (none)"
                return "\n".join(f"  - {it.get(key)}: {it.get('text')}" for it in items)

            allow_open = st.get("k_init") == 1 and r == 1
            open_rule = (
                "- You may open at most 1 new option column from the proposed FOR/AGAINST items.\n"
                if allow_open else "- Only keep additions targeting options already on the board.\n"
            )
            user = (
                f"CURRENT EVIDENCE BOARD (round {r}):\n\n{board}\n\n"
                "PROPOSED NEW ENTRIES (anonymized & shuffled):\n"
                f"FOR proposals:\n{_fmt_props(for_items)}\n"
                f"AGAINST proposals:\n{_fmt_props(against_items)}\n"
                f"CHALLENGE proposals:\n{_fmt_props(chal_items, key='target_id')}\n\n"
                "Task: Deduplicate against the existing board and merge competing proposals cleanly.\n"
                f"{open_rule}"
                f"- Emit at most 1 new bullet per (option, side); hard cap is {self._max_per_col()} bullets per side.\n"
                "- Keep at most 1 challenge per existing unchallenged entry ID; never delete existing entries.\n\n"
                "Reply with JSON only:\n"
                '{"additions": [{"option": "<label>", "side": "for|against", "text": "<cleaned <=25 words>"}], '
                '"challenges": [{"target_id": "<entry id>", "text": "<cleaned <=25 words>"}]}'
            )
            return [Call(
                ctx.run_id, t, phase, "clerk", sys_user(_EB_CLERK_SYSTEM, user),
                info={"round": r, "protocol": self.id, "subphase": "clerk", "model_slot": "base"},
            )]

        if subphase == "vet":
            challenged = self._challenged_entries(st)
            if not challenged:
                return []
            cs = []
            for a in ctx.agents:
                rng = seeded_rng(ctx.run_id, "eb_vet_view", r, a)
                board = self._render_board(st, ctx, rng, show_vet=False)
                items = list(challenged)
                rng.shuffle(items)
                chal_block = "\n".join(
                    f"  - [{c['id']}] ({c['option']} {c['side'].upper()}): \"{c['text']}\"\n"
                    f"      CHALLENGE: \"{c['challenge_text']}\""
                    for c in items
                )
                user = (
                    f"{ctx.task}\n\n"
                    f"EVIDENCE BOARD (context):\n\n{board}\n\n"
                    "ROUND 4 — VET CHALLENGED ENTRIES:\n"
                    "For each challenged entry below, rule whether the original claim STANDS or FALLS "
                    "based strictly on the case vignette and medical facts.\n\n"
                    f"{chal_block}\n\n"
                    "Reply with JSON only:\n"
                    '{"rulings": [{"target_id": "<entry id>", "verdict": "STANDS|FALLS", "reason": "<=20 words"}]}'
                )
                cs.append(Call(
                    ctx.run_id, t, phase, a, sys_user(_EB_SYSTEM, user),
                    info={"round": r, "protocol": self.id, "subphase": "vet"},
                ))
            return cs

        # subphase == "" (Round 5 primary voting phase)
        cs = []
        for a in ctx.agents:
            rng = seeded_rng(ctx.run_id, "eb_vote_view", r, a)
            board = self._render_board(st, ctx, rng, show_vet=True)
            user = (
                f"{ctx.task}\n\n"
                "FINAL EVIDENCE BOARD (columns shuffled; no authorship or vote counts):\n\n"
                f"{board}\n\n"
                "Cast your private final answer based strictly on the case and the strongest medical evidence on the board.\n\n"
                f"{ctx.fmt}"
            )
            cs.append(Call(
                ctx.run_id, t, phase, a, sys_user(_EB_SYSTEM, user),
                info={"round": r, "protocol": self.id},
            ))
        return cs

    # ------------------------------------------------------------ parsing
    def _parse_entry(self, obj, labels: list[str]) -> dict | None:
        if not isinstance(obj, dict):
            return None
        opt = norm_label(obj.get("option"), labels)
        txt = short_text(obj.get("text"), 300)
        if not opt or not txt:
            return None
        return {"option": opt, "text": txt}

    def _parse_challenge(self, obj) -> dict | None:
        if not isinstance(obj, dict):
            return None
        tid = obj.get("target_id")
        txt = short_text(obj.get("text"), 300)
        if not isinstance(tid, str) or not tid.strip() or not txt:
            return None
        return {"target_id": tid.strip().upper(), "text": txt}

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        sub = _subphase_of(call.phase)
        labels = ctx.spec.get("labels") or []
        if sub == "post":
            obj = safe_json(text)
            if not isinstance(obj, dict):
                return None
            if not any(k in obj for k in ("for", "against", "challenge")):
                return None
            f_ent = self._parse_entry(obj.get("for"), labels)
            a_ent = self._parse_entry(obj.get("against"), labels)
            if f_ent and a_ent and f_ent["option"] == a_ent["option"]:
                return None
            return {
                "for": f_ent,
                "against": a_ent,
                "challenge": self._parse_challenge(obj.get("challenge")),
            }
        if sub == "clerk":
            obj = safe_json(text)
            if not isinstance(obj, dict):
                return None
            if not any(k in obj for k in ("additions", "challenges")):
                return None
            raw_adds = obj.get("additions", [])
            raw_chals = obj.get("challenges", [])
            if not isinstance(raw_adds, list) or not isinstance(raw_chals, list):
                return None
            adds = []
            for it in raw_adds:
                if not isinstance(it, dict):
                    continue
                opt = norm_label(it.get("option"), labels)
                side = str(it.get("side") or "").strip().lower()
                txt = short_text(it.get("text"), 300)
                if opt and side in ("for", "against") and txt:
                    adds.append({"option": opt, "side": side, "text": txt})
            chals = []
            for it in raw_chals:
                c = self._parse_challenge(it)
                if c:
                    chals.append(c)
            return {"additions": adds, "challenges": chals}
        if sub == "vet":
            obj = safe_json(text)
            if not isinstance(obj, dict) or not isinstance(obj.get("rulings"), list):
                return None
            rulings = []
            seen = set()
            for it in obj["rulings"]:
                if not isinstance(it, dict):
                    continue
                tid = it.get("target_id")
                ver = str(it.get("verdict") or "").strip().upper()
                rsn = short_text(it.get("reason"), 240)
                if isinstance(tid, str) and tid.strip() and ver in ("STANDS", "FALLS"):
                    tid_u = tid.strip().upper()
                    if tid_u not in seen:
                        seen.add(tid_u)
                        rulings.append({"target_id": tid_u, "verdict": ver, "reason": rsn})
            return {"rulings": rulings}
        return S.parse_answer(ctx.spec, text)

    # ------------------------------------------------------------ deterministic merge & state transitions
    def _ensure_new_col(self, st: dict, opt: str) -> None:
        if opt in st["columns"]:
            return
        st["columns"][opt] = {
            "option": opt,
            "rank_tag": "candidate",
            "for": [],
            "against": [],
        }
        st["next_id"][opt] = {"F": 1, "A": 1}

    def _merge_bullets_and_challenges(
        self,
        st: dict,
        r: int,
        run_id: str,
        for_by_opt: dict[str, list[str]],
        against_by_opt: dict[str, list[str]],
        chal_by_tid: dict[str, list[str]],
        source_mode: str,
    ) -> None:
        cols = st["columns"]
        # Snapshot existing entries BEFORE adding new bullets (case-insensitive ID lookup for lowercase-label benchmarks).
        existing_entries = self._all_entry_map(st)
        existing_by_upper = {k.upper(): v for k, v in existing_entries.items()}
        max_cap = self._max_per_col()
        thresh = self._dedup_threshold()

        # Optional: when K_init == 1 in Round 1, allow opening at most 1 new column.
        if st.get("k_init") == 1 and r == 1 and len(cols) == 1:
            new_opts = sorted({
                o for o in (*for_by_opt.keys(), *against_by_opt.keys())
                if o not in cols
            })
            if new_opts:
                chosen_new = seeded_rng(run_id, "eb_open_col", r).choice(new_opts)
                self._ensure_new_col(st, chosen_new)
                st["merge_log"].append({"round": r, "mode": source_mode, "opened_column": chosen_new})

        # Merge at most 1 new bullet per (column, side) per round.
        for opt in sorted(cols.keys()):
            col = cols[opt]
            for side, pool_map in (("for", for_by_opt), ("against", against_by_opt)):
                cands = pool_map.get(opt) or []
                if not cands:
                    continue
                if len(col[side]) >= max_cap:
                    continue
                existing_texts = [e["text"] for e in col[side]]
                unique_cands = [
                    txt for txt in cands
                    if txt and all(jaccard_tokens(txt, ex) <= thresh for ex in existing_texts)
                ]
                if not unique_cands:
                    continue
                # Cluster same-round duplicate submissions before sampling so repeated majority claims don't get extra weight!
                clusters: list[list[str]] = []
                for txt in unique_cands:
                    placed = False
                    for cl in clusters:
                        if jaccard_tokens(txt, cl[0]) > thresh:
                            cl.append(txt)
                            placed = True
                            break
                    if not placed:
                        clusters.append([txt])
                rng_pick = seeded_rng(run_id, "eb_pick", r, opt, side)
                chosen_cluster = rng_pick.choice(clusters)
                chosen_text = rng_pick.choice(chosen_cluster)
                prefix = "F" if side == "for" else "A"
                eid = f"{opt}-{prefix}{st['next_id'][opt][prefix]}"
                st["next_id"][opt][prefix] += 1
                col[side].append({
                    "id": eid,
                    "text": chosen_text,
                    "challenge": None,
                    "vet": None,
                })
                st["merge_log"].append({
                    "round": r, "mode": source_mode, "added": eid, "option": opt, "side": side,
                })

        # Attach at most 1 challenge per existing unchallenged bullet ID (never delete original bullet).
        for tid in sorted(chal_by_tid.keys()):
            entry = existing_entries.get(tid) or existing_by_upper.get(str(tid).upper())
            if entry is None or entry.get("challenge") is not None:
                continue
            cands = [t for t in chal_by_tid[tid] if t]
            if not cands:
                continue
            chosen_chal = seeded_rng(run_id, "eb_chal", r, entry["id"]).choice(cands)
            entry["challenge"] = {"text": chosen_chal, "round": r}
            st["merge_log"].append({"round": r, "mode": source_mode, "challenged": entry["id"]})

    def _deterministic_merge_from_posts(self, st: dict, r: int, run_id: str, posts: dict[str, dict], mode: str) -> None:
        for_by_opt: dict[str, list[str]] = {}
        against_by_opt: dict[str, list[str]] = {}
        chal_by_tid: dict[str, list[str]] = {}
        for a in sorted(posts.keys()):
            p = posts.get(a)
            if not p or p.get("failed"):
                continue
            f = p.get("for")
            if isinstance(f, dict) and f.get("option") and f.get("text"):
                for_by_opt.setdefault(f["option"], []).append(f["text"])
            ag = p.get("against")
            if isinstance(ag, dict) and ag.get("option") and ag.get("text"):
                against_by_opt.setdefault(ag["option"], []).append(ag["text"])
            ch = p.get("challenge")
            if isinstance(ch, dict) and ch.get("target_id") and ch.get("text"):
                chal_by_tid.setdefault(ch["target_id"], []).append(ch["text"])
        self._merge_bullets_and_challenges(st, r, run_id, for_by_opt, against_by_opt, chal_by_tid, mode)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        st = copy.deepcopy(state)
        if not (st.get("columns") or {}):
            return st

        if subphase == "post":
            if self._merge_mode() == "clerk":
                st["pending_posts"] = copy.deepcopy(results or {})
            else:
                self._deterministic_merge_from_posts(st, r, ctx.run_id, results or {}, "deterministic")
            return st

        if subphase == "clerk":
            pending = st.get("pending_posts") or {}
            clk = (results or {}).get("clerk")
            if clk and not clk.get("failed"):
                for_by_opt: dict[str, list[str]] = {}
                against_by_opt: dict[str, list[str]] = {}
                chal_by_tid: dict[str, list[str]] = {}
                for it in clk.get("additions") or []:
                    if not isinstance(it, dict):
                        continue
                    opt, side, txt = it.get("option"), it.get("side"), it.get("text")
                    if opt and side == "for" and txt:
                        for_by_opt.setdefault(opt, []).append(txt)
                    elif opt and side == "against" and txt:
                        against_by_opt.setdefault(opt, []).append(txt)
                for it in clk.get("challenges") or []:
                    if isinstance(it, dict) and it.get("target_id") and it.get("text"):
                        chal_by_tid.setdefault(it["target_id"], []).append(it["text"])
                self._merge_bullets_and_challenges(st, r, ctx.run_id, for_by_opt, against_by_opt, chal_by_tid, "clerk")
            else:
                self._deterministic_merge_from_posts(st, r, ctx.run_id, pending, "clerk_fallback")
            st["pending_posts"] = {}
            return st

        if subphase == "vet":
            challenged = self._challenged_entries(st)
            if not challenged:
                return st
            entry_map = self._all_entry_map(st)
            falls_thresh = math.ceil(0.75 * max(1, len(ctx.agents)))
            for ch_info in challenged:
                tid = ch_info["id"]
                stands, falls = 0, 0
                fall_reasons = []
                for a in sorted((results or {}).keys()):
                    res = results.get(a)
                    if not res or res.get("failed"):
                        continue
                    for rl in res.get("rulings") or []:
                        if str(rl.get("target_id") or "").upper() == tid.upper():
                            if rl.get("verdict") == "FALLS":
                                falls += 1
                                if rl.get("reason"):
                                    fall_reasons.append(rl["reason"])
                            elif rl.get("verdict") == "STANDS":
                                stands += 1
                            break
                if falls >= falls_thresh:
                    status = "CONTESTED/WEAKENED"
                    if fall_reasons:
                        rng = seeded_rng(ctx.run_id, "eb_vet_note", r, tid)
                        jitter = {i: rng.random() for i in range(len(fall_reasons))}
                        best_i = max(range(len(fall_reasons)), key=lambda i: (len(fall_reasons[i]), jitter[i]))
                        counter_note = fall_reasons[best_i]
                    else:
                        counter_note = ch_info["challenge_text"]
                elif stands == 0 and falls == 0:
                    status = "UNREVIEWED"
                    counter_note = ""
                elif stands > falls:
                    status = "STANDS"
                    counter_note = ""
                else:
                    status = "INCONCLUSIVE"
                    counter_note = ""
                vet_rec = {
                    "stands": stands,
                    "falls": falls,
                    "threshold": falls_thresh,
                    "status": status,
                    "counter_note": counter_note,
                }
                entry_map[tid]["vet"] = vet_rec
                st["vet_summary"][tid] = vet_rec
            return st

        return st

    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        if not (state.get("columns") or {}):
            return None
        rng = seeded_rng(ctx.run_id, "eb_readout")
        tied = tied_leaders(history, 5)
        tie_line = f"\n\nTied leading options from final ballots (choose one): {', '.join(tied)}" if len(tied) > 1 else ""
        return (
            "Finished Evidence Board (columns shuffled; no authorship or vote counts):\n\n"
            + self._render_board(state, ctx, rng, show_vet=True)
            + tie_line
        )

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        tied = tied_leaders(history, 5)
        if len(tied) > 1:
            return restricted_answer_fmt(ctx.spec, tied)
        return None

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        tied = tied_leaders(ctx.history, 5)
        if len(tied) > 1:
            return parse_label_in(text, ctx.spec, allowed=tied)
        return parse_label_in(text, ctx.spec)

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        k_cols = max(2, min(n_agents * max(1, int(k_r0 or 1)), 10))
        return 300 + k_cols * (110 + 70 * min(r, 4))
