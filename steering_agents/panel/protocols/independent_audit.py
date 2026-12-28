"""Protocol 8: Independent Medical Audit (`independent_audit`).

Zero-debate, isolated per-option verification control. Each unique Round 0 candidate is independently audited by:
  - a Falsifier trying to expose contradictions, wrong management step, missing clues, or a fatal flaw
  - a Matcher listing findings that strictly require the option plus a 0-4 support score
A deterministic rubric score selects the winner; only if the top two scores are within `runoff_margin` (default 1.0)
does Round 2 run a single blind pairwise runoff judge over the two tied options' audit cards.

See docs/communication_protocols.md (Protocol 8) for the full specification.
"""
from __future__ import annotations

import copy
from typing import Any

from ...mas import Call, sys_user
from .base import Protocol, RoundCtx, unique_candidates
from .helpers import (
    norm_label,
    parse_label_in,
    render_subset,
    restricted_answer_fmt,
    safe_json,
    seeded_rng,
    short_text,
)
from .registry import register

_FALSIFY_SYSTEM = (
    "You are an independent clinical auditor performing a blind exam-trap falsification check. "
    "You are shown a clinical case and ONLY one proposed answer option. "
    "Do not speculate about unseen peer opinions. Rely strictly on verifiable case facts and established medicine."
)

_MATCH_SYSTEM = (
    "You are an independent clinical auditor performing a blind evidence-matching check. "
    "You are shown a clinical case and ONLY one proposed answer option. "
    "Focus strictly on findings that specifically require this option rather than merely tolerating it."
)

_RUNOFF_SYSTEM = (
    "You are an impartial clinical runoff judge comparing two finalist options using their independent audit findings. "
    "Ignore presentation order and choose the option best supported by the case facts with the fewest real flaws."
)


def _strict_bool(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


def _clean_str_list(val: Any, *, max_items: int = 4, max_chars: int = 180) -> list[str] | None:
    if not isinstance(val, list):
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        txt = short_text(item, max_chars) if isinstance(item, str) else ""
        if txt and txt.lower() not in seen:
            seen.add(txt.lower())
            out.append(txt)
        if len(out) >= max_items:
            break
    return out


def _score_audit(falsify: dict | None, match: dict | None) -> float | None:
    """Compute rubric score S(c) from surviving audit roles (None if both failed)."""
    if falsify is None and match is None:
        return None
    score = 0.0
    if match is not None:
        score += 1.0 * len(match.get("specific_supports") or [])
        score += 0.5 * float(match.get("support_score") or 0.0)
    if falsify is not None:
        score -= 2.5 * len(falsify.get("hard_contradictions") or [])
        score -= 1.0 * len(falsify.get("missing_required_clues") or [])
        score -= 3.0 * (1.0 if falsify.get("wrong_target_step") else 0.0)
        score -= 4.0 * (1.0 if falsify.get("fatal_flaw") else 0.0)
    return round(score, 4)


def _format_audit_card(opt: str, audit: dict | None) -> str:
    audit = audit or {}
    f = audit.get("falsify")
    m = audit.get("match")
    lines = [f"Audit card for ({opt}):"]
    if m is None:
        lines.append("  Matcher: (unavailable)")
    else:
        ss = m.get("specific_supports") or []
        lines.append(f"  Matcher specific supports: {'; '.join(ss) if ss else '(none listed)'}")
        lines.append(f"  Matcher support score (0-4): {m.get('support_score', 0)}")
    if f is None:
        lines.append("  Falsifier: (unavailable)")
    else:
        hc = f.get("hard_contradictions") or []
        mr = f.get("missing_required_clues") or []
        lines.append(f"  Falsifier hard contradictions: {'; '.join(hc) if hc else '(none)'}")
        lines.append(f"  Falsifier missing required clues: {'; '.join(mr) if mr else '(none)'}")
        lines.append(f"  Falsifier wrong target step: {'yes' if f.get('wrong_target_step') else 'no'}")
        lines.append(f"  Falsifier fatal flaw: {'yes' if f.get('fatal_flaw') else 'no'}")
    return "\n".join(lines)


@register("independent_audit")
class IndependentAuditProtocol(Protocol):
    """Zero-debate per-option Falsifier + Matcher audit with conditional blind top-2 runoff."""

    default_orchestrator_policy = "never"

    def __init__(self, proto_id: str, params: dict[str, Any] | None = None):
        super().__init__(proto_id, params)
        self.params["orchestrator_policy"] = "never"

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        margin = self.params.get("runoff_margin", 1.0)
        if float(margin) < 0:
            raise ValueError(f"protocol {self.id}: runoff_margin must be >= 0")

    def n_rounds(self, cfg: dict) -> int:
        return 2

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        return "never"

    def subphases(self, r: int, cfg: dict) -> list[str]:
        if r == 1:
            return ["audit"]
        if r == 2:
            return ["runoff"]
        return []

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        pool = sorted(unique_candidates(r0).keys())
        return {
            "pool": pool,
            "audits": {opt: {"falsify": None, "match": None} for opt in pool},
            "scores": {},
            "partial_audit": [],
            "top2_tie": False,
            "top2": [],
            "runoff_order": [],
            "runoff": None,
        }

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        pool = ctx.state.get("pool") or []
        if len(pool) < 2:
            return []
        t = r + 1
        phase = f"rev:{self.id}:{subphase}" if subphase else f"rev:{self.id}"
        if r == 1 and subphase == "audit":
            out: list[Call] = []
            for opt in pool:
                subset_text = render_subset(ctx, [opt], header="Candidate option under audit:")
                falsify_user = (
                    f"{subset_text}\n\n"
                    f"Assume option ({opt}) is an exam trap. Audit it strictly against the case stem:\n"
                    "- hard_contradictions: up to 4 short verbatim contradictions in the case (empty if none)\n"
                    "- wrong_target_step: true if this answers the wrong question or wrong diagnostic/management step\n"
                    "- missing_required_clues: up to 4 required findings absent from the case (empty if none)\n"
                    "- fatal_flaw: true only if a definitive clinical flaw rules this option out\n\n"
                    'Reply with JSON only: {"option": "' + opt + '", '
                    '"hard_contradictions": ["..."], "wrong_target_step": false, '
                    '"missing_required_clues": ["..."], "fatal_flaw": false}'
                )
                match_user = (
                    f"{subset_text}\n\n"
                    f"Evaluate how specifically the case stem supports option ({opt}):\n"
                    "- specific_supports: up to 4 short verbatim findings that specifically require this option "
                    "(not findings compatible with many diagnoses/steps)\n"
                    "- support_score: integer 0 to 4 (0=unrelated, 1=weak, 2=partial, 3=strong, 4=definitive match)\n\n"
                    'Reply with JSON only: {"option": "' + opt + '", '
                    '"specific_supports": ["..."], "support_score": 0}'
                )
                out.append(Call(
                    ctx.run_id, t, phase, f"audit_{opt}_falsify",
                    sys_user(_FALSIFY_SYSTEM, falsify_user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "subphase": subphase,
                        "role": "falsify",
                        "option": opt,
                        "model_slot": "base",
                    },
                ))
                out.append(Call(
                    ctx.run_id, t, phase, f"audit_{opt}_match",
                    sys_user(_MATCH_SYSTEM, match_user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "subphase": subphase,
                        "role": "match",
                        "option": opt,
                        "model_slot": "base",
                    },
                ))
            return out

        if r == 2 and subphase == "runoff":
            if not ctx.state.get("top2_tie"):
                return []
            order = list(ctx.state.get("runoff_order") or ctx.state.get("top2") or [])
            if len(order) < 2:
                return []
            audits = ctx.state.get("audits") or {}
            cards = "\n\n".join(_format_audit_card(opt, audits.get(opt)) for opt in order)
            subset_text = render_subset(ctx, order, header="Finalist options:")
            user = (
                f"{subset_text}\n\n"
                "Independent audit cards for the two finalists (randomized order, no vote counts):\n\n"
                f"{cards}\n\n"
                "Compare the clinical facts and audit findings directly. Choose the better-supported option.\n\n"
                f"{restricted_answer_fmt(ctx.spec, order)}"
            )
            return [Call(
                ctx.run_id, t, phase, "audit_runoff",
                sys_user(_RUNOFF_SYSTEM, user),
                info={
                    "round": r,
                    "protocol": self.id,
                    "subphase": subphase,
                    "options": order,
                    "model_slot": "base",
                },
            )]
        return []

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        info = call.info or {}
        sub = info.get("subphase") or (call.phase.split(":", 2)[2] if call.phase.count(":") >= 2 else "")
        if sub == "audit":
            obj = safe_json(text)
            if obj is None:
                return None
            opt = info.get("option")
            role = info.get("role")
            labels = ctx.spec.get("labels") or []
            if "option" in obj and obj.get("option") is not None:
                echoed = norm_label(obj.get("option"), labels) if labels else str(obj.get("option")).strip()
                if echoed is None or (opt is not None and echoed != opt):
                    return None
            if role == "falsify":
                hc = _clean_str_list(obj.get("hard_contradictions"))
                mc = _clean_str_list(obj.get("missing_required_clues"))
                wts = _strict_bool(obj.get("wrong_target_step"))
                ff = _strict_bool(obj.get("fatal_flaw"))
                if hc is None or mc is None or wts is None or ff is None:
                    return None
                return {
                    "option": opt,
                    "role": "falsify",
                    "hard_contradictions": hc,
                    "wrong_target_step": wts,
                    "missing_required_clues": mc,
                    "fatal_flaw": ff,
                }
            if role == "match":
                ss = _clean_str_list(obj.get("specific_supports"))
                raw_score = obj.get("support_score")
                if ss is None or isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                    return None
                try:
                    score = float(raw_score)
                except (TypeError, ValueError, OverflowError):
                    return None
                if score != score or not (0.0 <= score <= 4.0) or score != int(score):
                    return None
                return {
                    "option": opt,
                    "role": "match",
                    "specific_supports": ss,
                    "support_score": float(int(score)),
                }
            return None

        if sub == "runoff":
            allowed = info.get("options") or ctx.state.get("top2") or []
            return parse_label_in(text, ctx.spec, allowed=allowed) if allowed else None

        return super().parse(call, text, ctx)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        st = copy.deepcopy(state)
        pool = list(st.get("pool") or [])
        if len(pool) < 2:
            return st

        if r == 1 and subphase == "audit":
            audits: dict[str, dict] = {}
            scores: dict[str, float | None] = {}
            partial: list[str] = []
            missing_roles: dict[str, list[str]] = {}
            for opt in pool:
                f_res = results.get(f"audit_{opt}_falsify")
                m_res = results.get(f"audit_{opt}_match")
                f_ok = f_res if (isinstance(f_res, dict) and not f_res.get("failed")) else None
                m_ok = m_res if (isinstance(m_res, dict) and not m_res.get("failed")) else None
                audits[opt] = {"falsify": f_ok, "match": m_ok}
                miss = [r_name for r_name, ok in (("falsify", f_ok), ("match", m_ok)) if ok is None]
                if miss:
                    partial.append(opt)
                    missing_roles[opt] = miss
                scores[opt] = _score_audit(f_ok, m_ok)

            eligible = [opt for opt in pool if scores[opt] is not None]
            rng_rank = seeded_rng(ctx.run_id, "audit_rank")
            jitter = {opt: rng_rank.random() for opt in pool}
            ranked = sorted(eligible, key=lambda opt: (scores[opt], jitter[opt]), reverse=True)
            margin = float(self.params.get("runoff_margin", 1.0))
            if len(ranked) >= 2:
                c1, c2 = ranked[0], ranked[1]
                top2 = [c1, c2]
                top2_tie = (scores[c1] - scores[c2]) <= (margin + 1e-9)
            elif len(ranked) == 1:
                top2 = [ranked[0]]
                top2_tie = False
            else:
                top2 = []
                top2_tie = False

            runoff_order: list[str] = []
            if top2_tie:
                runoff_order = list(top2)
                seeded_rng(ctx.run_id, "audit_runoff_order").shuffle(runoff_order)

            st["audits"] = audits
            st["scores"] = scores
            st["partial_audit"] = partial
            st["missing_roles"] = missing_roles
            st["top2"] = top2
            st["top2_tie"] = top2_tie
            st["runoff_order"] = runoff_order
            return st

        if r == 2 and subphase == "runoff":
            res = results.get("audit_runoff")
            top2_set = set(st.get("top2") or [])
            if isinstance(res, dict) and not res.get("failed") and res.get("label") in top2_set:
                st["runoff"] = {
                    "label": res["label"],
                    "rationale": short_text(res.get("rationale", ""), 400),
                }
            return st

        return st

    def decide(self, state: dict, history: list[dict], orch: dict | None, ctx: RoundCtx) -> dict | None:
        pool = list(state.get("pool") or [])
        if len(pool) == 0:
            return {"failed": True, "reason": "no_r0_candidates", "pool": []}
        if len(pool) == 1:
            return {
                "label": pool[0],
                "pass_through": True,
                "pool": pool,
                "scores": {},
                "partial_audit": [],
                "top2_tie": False,
                "runoff_used": False,
            }
        scores = dict(state.get("scores") or {})
        partial = list(state.get("partial_audit") or [])
        missing_roles = dict(state.get("missing_roles") or {})
        top2 = list(state.get("top2") or [])
        if not any(v is not None for v in scores.values()):
            return {
                "failed": True,
                "reason": "all_audits_failed",
                "pool": pool,
                "scores": scores,
                "partial_audit": partial,
                "missing_roles": missing_roles,
                "top2_tie": False,
                "top2": [],
                "runoff_used": False,
            }
        runoff = state.get("runoff")
        if state.get("top2_tie") and isinstance(runoff, dict) and runoff.get("label") in set(top2):
            return {
                "label": runoff["label"],
                "decided_by": "runoff",
                "pool": pool,
                "scores": scores,
                "partial_audit": partial,
                "missing_roles": missing_roles,
                "top2_tie": True,
                "top2": top2,
                "runoff_used": True,
            }
        eligible = [opt for opt in pool if scores.get(opt) is not None]
        winner = top2[0] if (top2 and scores.get(top2[0]) is not None) else eligible[0]
        return {
            "label": winner,
            "decided_by": "single_survivor" if len(eligible) == 1 else "rubric",
            "pool": pool,
            "scores": scores,
            "partial_audit": partial,
            "missing_roles": missing_roles,
            "top2_tie": bool(state.get("top2_tie")),
            "top2": top2,
            "runoff_used": False,
        }

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        return 180 if r == 1 else 650
