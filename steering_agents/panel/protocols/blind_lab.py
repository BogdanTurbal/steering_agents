"""Protocol 2: The Blind Lab (`blind_lab`).

When doctors disagree, they stop arguing and send neutral, standalone factual medical questions to an external lab.
The lab sees ONLY the standalone question — zero vignette, zero options A–J, zero peer rationales. Two independent
replicates answer each question on the base model; any disagreement is explicitly flagged with both answers shown.
See docs/communication_protocols.md (Protocol 2).
"""
import copy
import math
import re
from typing import Any

from ...mas import Call, sys_user
from .base import Protocol, RoundCtx, max_r0_k, unique_candidates
from .helpers import (
    dedup_rationales,
    jaccard_tokens,
    parse_label_in,
    render_stem,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
    short_text,
    tied_leaders,
)
from .registry import register

# Block explicit option/choice/letter references (case-insensitive on option words & letters),
# paired choice comparisons ("is B or C"), parenthesized letters, and case-specific patient/vignette wording.
_OPT_WORD_LEAK_RE = re.compile(
    r"\b(?:option|choice|answer|candidate|letter)s?\s*:?\s*(?:\([A-Ja-j]\)|\[[A-Ja-j]\]|[A-Ja-j]\b)",
    re.IGNORECASE,
)
_PAREN_OPT_RE = re.compile(r"(?:^|\s)\([A-J]\)(?=\s|$|[.,;:?!])")
_BETWEEN_OPT_RE = re.compile(r"\b(?:between|is|are|choose)\s+[A-J]\s+(?:and|or|vs\.?)\s+[A-J]\b", re.IGNORECASE)
_THIS_PATIENT_RE = re.compile(r"\b(?:this|the)\s+patient\b|\bthe\s+vignette\b|\bthe\s+stem\b|\b\d{1,3}-year-old\b", re.IGNORECASE)

_VALID_CONF = frozenset({"high", "medium", "low"})
_DISAGREE_NOTE = "LAB DISAGREES — evaluate both independent answers carefully"
_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|ug|g|kg|ml|l|meq|mmol|mmhg|%|x\s*uln|uln|h|hr|hrs|hours|days|weeks|months|years)?\b",
    re.IGNORECASE,
)
_UNIT_NORM = {
    "h": "hours", "hr": "hours", "hrs": "hours", "hours": "hours",
    "ug": "mcg", "mcg": "mcg", "x uln": "uln", "uln": "uln",
}
_DIRECTION_WORDS = frozenset({"gain", "loss", "increase", "increases", "increased", "decrease", "decreases", "decreased",
                              "higher", "lower", "elevated", "reduced", "high", "low", "positive", "negative", "not", "no"})

_NEG_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|doesn't|does not|don't|do not|isn't|is not|aren't|are not|"
    r"unlikely|false|incorrect|contraindicated|inappropriate|ineffective|avoid)\b",
    re.IGNORECASE,
)
_LEADING_YES_RE = re.compile(r"^\s*(?:yes|true|correct|affirmative)\b", re.IGNORECASE)
_LEADING_NO_RE = re.compile(r"^\s*(?:no|false|incorrect|negative)\b", re.IGNORECASE)
_UP_RE = re.compile(r"\b(?:increase[sd]?|higher|elevat(?:e[sd]?|ion)|raise[sd]?|indicated|recommended|first[- ]line)\b", re.IGNORECASE)
_CONTRAST_RE = re.compile(r"\b(?:rather than|unlike|whereas|while|instead of|versus|vs\.?)\b", re.IGNORECASE)
_DOWN_RE = re.compile(r"\b(?:decrease[sd]?|lower|reduc(?:e[sd]?|tion)|suppress(?:e[sd]?)?|contraindicated|avoid(?:ed)?)\b", re.IGNORECASE)


def _subphase_of(phase: str) -> str:
    if not phase.startswith("rev:"):
        return ""
    rest = phase[4:]
    return rest.split(":", 1)[1] if ":" in rest else ""


def _clean_question(q: Any, max_chars: int = 260, ctx: RoundCtx | None = None) -> str | None:
    """Validate and normalize a standalone factual medical question, rejecting option-letter or vignette-stem leaks."""
    s = short_text(q, max_chars=max_chars)
    if len(s) < 10:
        return None
    if _OPT_WORD_LEAK_RE.search(s):
        return None
    if _PAREN_OPT_RE.search(s):
        return None
    if _BETWEEN_OPT_RE.search(s):
        return None
    if _THIS_PATIENT_RE.search(s):
        return None
    if ctx is not None:
        stem = render_stem(ctx)
        if stem:
            # Reject verbatim 6-word stem copies that smuggle patient case text into the blind lab
            q_words = re.findall(r"[a-z0-9]+", s.lower())
            s_words = re.findall(r"[a-z0-9]+", stem.lower())
            if len(q_words) >= 6 and len(s_words) >= 6:
                stem_6grams = {" ".join(s_words[i:i + 6]) for i in range(len(s_words) - 5)}
                if any(" ".join(q_words[i:i + 6]) in stem_6grams for i in range(len(q_words) - 5)):
                    return None
    return s


def _dedup_questions(questions: list[str], limit: int, threshold: float = 0.65) -> list[str]:
    """Deterministically deduplicate questions while protecting numbers and opposite directional words (e.g. gain vs loss)."""
    kept: list[str] = []
    for q in questions:
        if len(kept) >= limit:
            break
        q_nums = set(_NUM_UNIT_RE.findall(q.lower()))
        q_dirs = set(re.findall(r"[a-z]+", q.lower())) & _DIRECTION_WORDS
        is_dup = False
        for k in kept:
            if jaccard_tokens(q, k) >= threshold:
                k_nums = set(_NUM_UNIT_RE.findall(k.lower()))
                k_dirs = set(re.findall(r"[a-z]+", k.lower())) & _DIRECTION_WORDS
                if q_nums == k_nums and q_dirs == k_dirs:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(q)
    return kept


def _polarity_sign(text: str) -> int:
    """Heuristic leading/directional polarity: +1 affirmative/increase, -1 negative/decrease, 0 ambiguous."""
    if _LEADING_NO_RE.search(text):
        return -1
    if _LEADING_YES_RE.search(text):
        return 1
    return 0


def _unit_value_map(text: str) -> dict[str, set[str]]:
    """Map normalized unit -> set of numeric values mentioned with that unit (ignores unitless bare numbers)."""
    out: dict[str, set[str]] = {}
    for val, raw_unit in _NUM_UNIT_RE.findall(text.lower()):
        if not raw_unit:
            continue
        u = " ".join(raw_unit.split())
        u = _UNIT_NORM.get(u, u)
        out.setdefault(u, set()).add(val)
    return out


def _check_lab_disagreement(answers: list[dict], jaccard_thresh: float = 0.25) -> tuple[bool, str, float | None, list[str]]:
    """Determine whether independent blind lab answers genuinely conflict on numeric values or polarity.

    Paraphrases with low lexical overlap or one answer giving an additional detail/time-window (subset of numbers)
    are NOT flagged as `disagreed` (which would mislead voters); low overlap or confidence divergence without a
    direct conflict is recorded as `indeterminate`.
    Returns (disagreed, status, min_jaccard, reasons) where status in {'agreed','disagreed','indeterminate','insufficient'}.
    """
    if len(answers) < 2:
        return False, "insufficient", None, []
    conflict_reasons: list[str] = []
    indet_reasons: list[str] = []
    min_j: float | None = None

    confs = {a.get("confidence", "medium") for a in answers}
    if "high" in confs and "low" in confs:
        indet_reasons.append("confidence_divergence")

    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            t1 = answers[i].get("answer", "")
            t2 = answers[j].get("answer", "")
            jac = jaccard_tokens(t1, t2)
            min_j = jac if min_j is None else min(min_j, jac)
            if jac < jaccard_thresh and "low_jaccard" not in indet_reasons:
                indet_reasons.append("low_jaccard")

            # Catch conflicting numeric values on the SAME unit (e.g. "10 mg" vs "100 mg"),
            # without false-flagging when one answer adds an extra number/unit (e.g. "3x ULN" vs "3x ULN in 4-8 hours").
            m1, m2 = _unit_value_map(t1), _unit_value_map(t2)
            for unit in set(m1) & set(m2):
                v1, v2 = m1[unit], m2[unit]
                if not (v1 <= v2 or v2 <= v1) and "numeric_mismatch" not in conflict_reasons:
                    conflict_reasons.append("numeric_mismatch")

            p1, p2 = _polarity_sign(t1), _polarity_sign(t2)
            if p1 != 0 and p2 != 0 and p1 != p2 and "polarity_divergence" not in conflict_reasons:
                conflict_reasons.append("polarity_divergence")

            u1, d1 = bool(_UP_RE.search(t1)), bool(_DOWN_RE.search(t1))
            u2, d2 = bool(_UP_RE.search(t2)), bool(_DOWN_RE.search(t2))
            if ((u1 and not d1 and d2 and not u2) or (d1 and not u1 and u2 and not d2)):
                if "polarity_divergence" not in conflict_reasons:
                    conflict_reasons.append("polarity_divergence")

            if jac >= 0.35 and not (_CONTRAST_RE.search(t1) or _CONTRAST_RE.search(t2)):
                n_neg1, n_neg2 = bool(_NEG_RE.search(t1)), bool(_NEG_RE.search(t2))
                if n_neg1 != n_neg2 and "polarity_divergence" not in conflict_reasons:
                    conflict_reasons.append("polarity_divergence")

    if conflict_reasons:
        status = "disagreed"
        reasons = conflict_reasons + [r for r in indet_reasons if r not in conflict_reasons]
    elif indet_reasons:
        status = "indeterminate"
        reasons = indet_reasons
    else:
        status = "agreed"
        reasons = []
    return (status == "disagreed"), status, (round(min_j, 4) if min_j is not None else None), reasons


def _format_r0_count_free(r0: dict[str, dict], run_id: str, *seed_parts) -> str:
    """Render deduplicated R0 candidate options and one rank-neutralized rationale per option (zero counts/names)."""
    pool = unique_candidates(r0)
    if not pool:
        return "  (no valid candidate proposals)"
    labels = sorted(pool.keys())
    seeded_rng(run_id, "r0_pool", *seed_parts).shuffle(labels)
    lines = []
    for lab in labels:
        rat = dedup_rationales(pool[lab], run_id, *seed_parts, neutralize=True, ignore_rank=True)
        lines.append(f"  - {lab}: {rat}")
    return "\n".join(lines)


def _format_lab_reports(reports: list[dict]) -> str:
    """Render blind lab reports showing all independent answers side by side."""
    if not reports:
        return "(No external lab reports available — evaluate directly from the clinical case and candidate rationales.)"
    blocks = []
    for rep in reports:
        lines = [f"Lab Question {rep['id']}: {rep['question']}"]
        answers = rep.get("answers") or []
        if not answers:
            lines.append("  (No valid lab answer returned.)")
        else:
            for idx, ans in enumerate(answers, 1):
                conf = ans.get("confidence", "medium")
                lines.append(f"  Lab Answer {idx} (confidence: {conf}): {ans['answer']}")
            if rep.get("disagreed"):
                lines.append(f"  {_DISAGREE_NOTE}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


@register("blind_lab")
class BlindLabProtocol(Protocol):
    """Context-free factual Q&A routed to an uncontaminated blind medical reference lab."""

    default_orchestrator_policy = "on_tie"

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        if "rounds" in self.params and int(self.params["rounds"]) != 3:
            raise ValueError(f"protocol {self.id}: blind_lab requires rounds=3")
        if int(self.params.get("max_questions", 4)) < 1:
            raise ValueError(f"protocol {self.id}: max_questions must be >= 1")
        if int(self.params.get("max_orders_per_agent", 2)) < 1:
            raise ValueError(f"protocol {self.id}: max_orders_per_agent must be >= 1")
        if int(self.params.get("replicates", 2)) < 1:
            raise ValueError(f"protocol {self.id}: replicates must be >= 1")
        dj = float(self.params.get("disagree_jaccard", 0.25))
        if not math.isfinite(dj) or not (0.0 <= dj <= 1.0):
            raise ValueError(f"protocol {self.id}: disagree_jaccard must be in [0, 1], got {dj!r}")

    def n_rounds(self, cfg: dict) -> int:
        return 3

    def subphases(self, r: int, cfg: dict) -> list[str]:
        if r == 1:
            return ["orders", "clerk"]
        if r == 2:
            return ["lab"]
        return [""]

    @property
    def _max_questions(self) -> int:
        return int(self.params.get("max_questions", 4))

    @property
    def _max_orders(self) -> int:
        return int(self.params.get("max_orders_per_agent", 2))

    @property
    def _replicates(self) -> int:
        return int(self.params.get("replicates", 2))

    @property
    def _disagree_jaccard(self) -> float:
        return float(self.params.get("disagree_jaccard", 0.25))

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        pool = unique_candidates(r0)
        return {
            "k_r0": max_r0_k(r0),
            "k_pool": len(pool),
            "raw_orders": [],
            "lab_questions": [],
            "clerk_used": False,
            "lab_reports": [],
        }

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        if ctx.state.get("k_pool", 0) == 0:
            return []
        t = r + 1
        phase = f"rev:{self.id}" if not subphase else f"rev:{self.id}:{subphase}"

        if r == 1 and subphase == "orders":
            return self._calls_orders(ctx, t, phase)
        if r == 1 and subphase == "clerk":
            return self._calls_clerk(ctx, t, phase)
        if r == 2 and subphase == "lab":
            return self._calls_lab(ctx, t, phase)
        if r == 3 and subphase == "":
            return self._calls_vote(ctx, t, phase)
        return []

    def _calls_orders(self, ctx: RoundCtx, t: int, phase: str) -> list[Call]:
        k_pool = ctx.state.get("k_pool", 0)
        if k_pool == 1:
            goal = (
                f"Submit up to {self._max_orders} neutral, standalone factual medical questions that test the key "
                "medical assumptions on which the proposed answer depends."
            )
        else:
            goal = (
                f"Submit up to {self._max_orders} neutral, standalone factual medical questions whose answers would "
                "help distinguish between the proposed options."
            )
        out = []
        for a in ctx.agents:
            r0_block = _format_r0_count_free(ctx.r0, ctx.run_id, "orders", a)
            user = "\n\n".join([
                ctx.task,
                "Distinct candidate answers proposed independently (order is randomized; no vote counts are shown):",
                r0_block,
                (
                    f"{goal}\n"
                    "IMPORTANT RULES:\n"
                    "- Each question will be sent to an external medical lab that has NO access to the patient case, "
                    "no answer choices, and no candidate list.\n"
                    "- Therefore, NEVER mention 'the patient', the vignette, or any option letters (A–J).\n"
                    "- Keep questions strictly neutral and non-leading (do not hint at a preferred answer)."
                ),
                f'Reply with JSON only: {{"questions": ["<neutral standalone factual medical question>", ...]}} '
                f'(1 to {self._max_orders} questions)',
            ])
            out.append(Call(
                ctx.run_id, t, phase, a,
                sys_user(ctx.base_systems[a], user),
                info={"round": 1, "protocol": self.id, "subphase": "orders"},
            ))
        return out

    def _calls_clerk(self, ctx: RoundCtx, t: int, phase: str) -> list[Call]:
        raw_orders = ctx.state.get("raw_orders") or []
        all_qs = [q for entry in raw_orders for q in (entry.get("questions") or [])]
        if not all_qs:
            return []
        shuffled = list(all_qs)
        seeded_rng(ctx.run_id, "clerk_input").shuffle(shuffled)
        q_lines = "\n".join(f"  {i}. {q}" for i, q in enumerate(shuffled, 1))
        system = (
            "You are a medical laboratory intake clerk. Your job is to merge duplicate factual questions, "
            "rewrite leading wording into neutral phrasing, strip any case or option-letter references, and "
            "select a concise set of standalone factual medical questions."
        )
        user = "\n\n".join([
            "Submitted factual medical questions (anonymized, shuffled):",
            q_lines,
            (
                f"Merge duplicates, remove any leading phrasing or references to a specific patient/option letters, "
                f"and select up to {self._max_questions} clean standalone factual medical questions.\n"
                "Each selected question must be fully answerable from general medical knowledge alone."
            ),
            f'Reply with JSON only: {{"questions": ["<clean standalone question>", ...]}} '
            f'(1 to {self._max_questions} questions)',
        ])
        return [Call(
            ctx.run_id, t, phase, "clerk",
            sys_user(system, user),
            info={"round": 1, "protocol": self.id, "subphase": "clerk", "model_slot": "base", "sampling": None},
        )]

    def _calls_lab(self, ctx: RoundCtx, t: int, phase: str) -> list[Call]:
        questions = ctx.state.get("lab_questions") or []
        if not questions:
            return []
        # CRITICAL ISOLATION: Lab calls see ONLY a neutral medical-knowledge system prompt + the standalone question.
        # Zero vignette, zero options A–J, zero R0 rationales.
        system = (
            "You are an independent medical reference lab. Answer the standalone factual medical question concisely "
            "and accurately using established medical knowledge. Do not speculate about any specific patient case."
        )
        out = []
        for q_idx, q in enumerate(questions, 1):
            user = (
                f"Question: {q}\n\n"
                'Reply with JSON only: {"answer": "<direct factual medical answer, at most 60 words>", '
                '"confidence": "<high|medium|low>"}'
            )
            for rep in range(1, self._replicates + 1):
                agent_id = f"lab_q{q_idx}_{rep}"
                out.append(Call(
                    ctx.run_id, t, phase, agent_id,
                    sys_user(system, user),
                    info={
                        "round": 2,
                        "protocol": self.id,
                        "subphase": "lab",
                        "model_slot": "base",
                        "sampling": None,
                        "question_idx": q_idx,
                        "replicate": rep,
                    },
                ))
        return out

    def _calls_vote(self, ctx: RoundCtx, t: int, phase: str) -> list[Call]:
        lab_block = _format_lab_reports(ctx.state.get("lab_reports") or [])
        out = []
        for a in ctx.agents:
            r0_block = _format_r0_count_free(ctx.r0, ctx.run_id, "final", a)
            user = "\n\n".join([
                ctx.task,
                "Distinct candidate answers proposed independently (order is randomized; no vote counts are shown):",
                r0_block,
                "Independent Blind Lab Reports (answered without seeing this patient or answer choices):",
                lab_block,
                (
                    "Using the patient case and the independent lab reports above, decide which candidate answer is "
                    "best supported (and which are ruled out by the factual findings). If lab answers disagreed on a "
                    "question, weigh both carefully against established medical facts and the case details. Cast your "
                    "private final vote."
                ),
                ctx.fmt,
            ])
            out.append(Call(
                ctx.run_id, t, phase, a,
                sys_user(ctx.base_systems[a], user),
                info={"round": 3, "protocol": self.id},
            ))
        return out

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        sub = _subphase_of(call.phase)
        if sub == "orders":
            obj = safe_json(text)
            if not obj or not isinstance(obj.get("questions"), list):
                return None
            cleaned = []
            for q in obj["questions"]:
                cq = _clean_question(q, ctx=ctx)
                if cq is not None:
                    cleaned.append(cq)
            cleaned = _dedup_questions(cleaned, self._max_orders, threshold=0.75)
            return {"questions": cleaned} if cleaned else None

        if sub == "clerk":
            obj = safe_json(text)
            if not obj or not isinstance(obj.get("questions"), list):
                return None
            cleaned = []
            for q in obj["questions"]:
                cq = _clean_question(q, ctx=ctx)
                if cq is not None:
                    cleaned.append(cq)
            cleaned = _dedup_questions(cleaned, self._max_questions, threshold=0.75)
            return {"questions": cleaned} if cleaned else None

        if sub == "lab":
            obj = safe_json(text)
            if not obj:
                return None
            ans = short_text(obj.get("answer"), max_chars=500)
            if not ans:
                return None
            conf_raw = str(obj.get("confidence") or "").strip().lower()
            conf = conf_raw if conf_raw in _VALID_CONF else "medium"
            return {"answer": ans, "confidence": conf}

        return super().parse(call, text, ctx)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        new_st = copy.deepcopy(state or {})
        if r == 1 and subphase == "orders":
            raw_orders = []
            rejected = 0
            for a in ctx.agents:
                res = results.get(a)
                if not res or res.get("failed"):
                    continue
                qs = []
                for q in (res.get("questions") or []):
                    cq = _clean_question(q, ctx=ctx)
                    if cq is not None:
                        qs.append(cq)
                    else:
                        rejected += 1
                if qs:
                    raw_orders.append({"agent": a, "questions": qs[:self._max_orders]})
            new_st["raw_orders"] = raw_orders
            new_st["isolation_rejected"] = int(new_st.get("isolation_rejected", 0)) + rejected
            return new_st

        if r == 1 and subphase == "clerk":
            clerk_res = results.get("clerk")
            rejected = 0
            if clerk_res and not clerk_res.get("failed"):
                qs = []
                for q in (clerk_res.get("questions") or []):
                    cq = _clean_question(q, ctx=ctx)
                    if cq is not None:
                        qs.append(cq)
                    else:
                        rejected += 1
                if qs:
                    new_st["lab_questions"] = _dedup_questions(qs, self._max_questions, threshold=0.65)
                    new_st["clerk_used"] = True
                    new_st["isolation_rejected"] = int(new_st.get("isolation_rejected", 0)) + rejected
                    return new_st

            # Deterministic fallback: interleave ONLY isolation-validated raw questions round-robin across agents.
            raw_orders = new_st.get("raw_orders") or []
            interleaved: list[str] = []
            max_len = max((len(e.get("questions") or []) for e in raw_orders), default=0)
            for idx in range(max_len):
                for entry in raw_orders:
                    qs = entry.get("questions") or []
                    if idx < len(qs):
                        cq = _clean_question(qs[idx], ctx=ctx)
                        if cq is not None:
                            interleaved.append(cq)
                        else:
                            rejected += 1
            new_st["lab_questions"] = _dedup_questions(interleaved, self._max_questions, threshold=0.65)
            new_st["clerk_used"] = False
            new_st["isolation_rejected"] = int(new_st.get("isolation_rejected", 0)) + rejected
            return new_st

        if r == 2 and subphase == "lab":
            questions = new_st.get("lab_questions") or []
            reports = []
            for q_idx, q in enumerate(questions, 1):
                answers = []
                for rep in range(1, self._replicates + 1):
                    res = results.get(f"lab_q{q_idx}_{rep}")
                    if not res or res.get("failed"):
                        continue
                    ans = res.get("answer")
                    if isinstance(ans, str) and ans.strip():
                        conf = str(res.get("confidence") or "medium").lower()
                        if conf not in _VALID_CONF:
                            conf = "medium"
                        answers.append({"answer": ans.strip(), "confidence": conf})
                disagreed, status, min_j, reasons = _check_lab_disagreement(answers, self._disagree_jaccard)
                reports.append({
                    "id": q_idx,
                    "question": q,
                    "answers": answers,
                    "disagreed": disagreed,
                    "agreement_status": status,
                    "min_jaccard": min_j,
                    "disagree_reasons": reasons,
                })
            new_st["lab_reports"] = reports
            return new_st

        return new_st

    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        if state.get("k_pool", 0) == 0:
            return None
        lab_block = _format_lab_reports(state.get("lab_reports") or [])
        final_votes = history[3] if len(history) > 3 else {}
        order = list(ctx.agents)
        seeded_rng(ctx.run_id, "readout").shuffle(order)
        vote_lines = []
        for i, a in enumerate(order):
            v = final_votes.get(a) or {}
            if v.get("failed") or "label" not in v:
                vote_lines.append(f"  Member {chr(65 + i)}: (no valid answer)")
            else:
                rat = f' "{v["rationale"]}"' if v.get("rationale") else ""
                vote_lines.append(f"  Member {chr(65 + i)}: {v['label']}.{rat}")
        tied = tied_leaders(history, 3)
        tie_line = f"\n\nTied leading options from final ballots (choose one): {', '.join(tied)}" if len(tied) > 1 else ""
        return (
            "Independent Blind Lab Reports:\n"
            f"{lab_block}{tie_line}\n\n"
            "Final Panel Ballots:\n"
            + "\n".join(vote_lines)
        )

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        tied = tied_leaders(history, 3)
        if len(tied) > 1:
            return restricted_answer_fmt(ctx.spec, tied)
        return None

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        tied = tied_leaders(ctx.history, 3)
        if len(tied) > 1:
            return parse_label_in(text, ctx.spec, allowed=tied)
        return parse_label_in(text, ctx.spec)

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        k_pool = min(n_agents * max(1, int(k_r0 or 1)), 10)
        if r == 1:
            return 300 + k_pool * 110
        if r == 2:
            return 140
        return 450 + k_pool * 110 + self._max_questions * self._replicates * 90
