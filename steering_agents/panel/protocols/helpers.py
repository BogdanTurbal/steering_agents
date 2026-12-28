"""Shared pure helpers for Round 1+ communication protocol plugins.

All helpers are deterministic (no unseeded global randomness) and never access gold/meta/oracle provenance.
"""
import json
import random
import re
from collections import Counter

from ...jsonio import extract_json
from .. import spec as S
from .base import RoundCtx, unique_candidates

_CHOICES_SPLIT_RE = re.compile(r"\n\s*Answer Choices\s*:", re.IGNORECASE)

# Explicit comparative / rank-leakage clauses seen in Qwen3.8 Ranked-Top-2 R0 rationales
_RANK_CLAUSE_PATTERNS = [
    re.compile(r",?\s*(?:thus\s+|therefore\s+)?making\s+it\s+(?:the\s+)?(?:less\s+likely|less\s+probable|second[- ]best|second|next\s+most\s+probable|runner[- ]up|most\s+likely|best\s+answer|top\s+choice)\b[^.;]*", re.IGNORECASE),
    re.compile(r",?\s*(?:though|although|however|but)\s+(?:it\s+is\s+)?(?:less\s+likely|less\s+probable|my\s+second|a\s+second|the\s+second)\b[^.;]*", re.IGNORECASE),
    re.compile(r"\b(?:is|as)\s+(?:my|the|a)?\s*(?:second[- ]best|second|next\s+most\s+probable|runner[- ]up|most\s+likely|top|best)\s+(?:choice|option|answer|candidate)\b[^.;]*", re.IGNORECASE),
    re.compile(r"\bless\s+(?:likely|probable)\s+than\b[^.;]*", re.IGNORECASE),
    re.compile(r"\b(?:second|2nd|first|1st)\s+(?:choice|most\s+likely|most\s+probable)\b[^.;]*", re.IGNORECASE),
]


def seeded_rng(run_id: str, *parts) -> random.Random:
    """Deterministic per-(run, parts) RNG using collision-free canonical JSON serialization."""
    key = json.dumps([str(run_id), *(str(p) for p in parts)], ensure_ascii=True, separators=(",", ":"))
    return random.Random(key)


def safe_json(text: str | None) -> dict | None:
    """Parse a JSON dict from model text (returns None if missing or not a dict)."""
    obj = extract_json(text or "")
    return obj if isinstance(obj, dict) else None


def norm_label(val, labels: list[str]) -> str | None:
    """Normalize a candidate label against `labels` (returns None if invalid or container/bool)."""
    return S._norm_label(val, labels)


def parse_label_in(text: str | None, spec: dict, allowed: list[str] | set[str] | None = None) -> dict | None:
    """Parse standard benchmark JSON answer, optionally restricting `label` to `allowed`."""
    parsed = S.parse_answer(spec, text)
    if parsed is None:
        return None
    if allowed is not None and parsed.get("label") not in set(allowed):
        return None
    return parsed


def option_text(ctx: RoundCtx, label: str) -> str:
    """Return '(<label>) <option text>' if structured options exist in ctx.item_input, else just '(<label>)'."""
    opts = (ctx.item_input or {}).get("options")
    if isinstance(opts, dict) and label in opts:
        return f"({label}) {str(opts[label]).strip()}"
    return f"({label})"


def render_stem(ctx: RoundCtx) -> str:
    """Return the vignette/question stem stripped of the full A-J Answer Choices block when structured options exist."""
    inp = ctx.item_input or {}
    q = inp.get("question")
    if isinstance(q, str) and isinstance(inp.get("options"), dict):
        return _CHOICES_SPLIT_RE.split(q, maxsplit=1)[0].strip()
    return ctx.task


def render_subset(ctx: RoundCtx, subset: list[str], *, header: str = "Candidate options:") -> str:
    """Render the stem + ONLY the listed candidate options (for isolated audit / 1-vs-1 matches)."""
    inp = ctx.item_input or {}
    opts = inp.get("options")
    if isinstance(opts, dict) and subset:
        stem = render_stem(ctx)
        lines = "\n".join(f"  {option_text(ctx, lab)}" for lab in subset)
        return f"{stem}\n\n{header}\n{lines}"
    return f"{ctx.task}\n\n{header} {', '.join(subset)}"


def neutralize_rationale(text: str) -> tuple[str, bool]:
    """Strip explicit rank / comparative preference clauses from a cached R0 rationale.

    Returns (cleaned_text, was_modified). Preserves clinical evidence while removing phrases such as
    'making it less likely than X' or 'second-best choice' that leak rank or third-option names into
    rank-blind protocols.
    """
    if not isinstance(text, str):
        return "", False
    orig = " ".join(text.strip().split())
    cleaned = orig
    for pat in _RANK_CLAUSE_PATTERNS:
        cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"[,;:\s]+$", "", cleaned).strip()
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    was_mod = cleaned != orig
    if len(cleaned) < 8:
        return "", True
    return cleaned, was_mod


def dedup_rationales(
    entry: dict,
    run_id: str,
    *seed_parts,
    neutralize: bool = False,
    ignore_rank: bool = False,
) -> str:
    """Pick one representative rationale from an endorsement pool entry without leaking popularity count.

    Sorts endorsements canonically by (rank, agent, rationale) before sampling so output never depends on
    dict insertion order. When `ignore_rank=True`, samples uniformly across all endorsements regardless of rank.
    When `neutralize=True`, strips explicit rank/comparative preference clauses from the chosen rationale.
    """
    ends = entry.get("endorsements") or []
    with_rat = [
        (int(e.get("rank", 1)), str(e.get("agent", "")), str(e.get("rationale")).strip())
        for e in ends
        if isinstance(e.get("rationale"), str) and e["rationale"].strip()
    ]
    if not with_rat:
        return "(no rationale provided)"
    with_rat.sort()
    if ignore_rank:
        pool = [r for _, _, r in with_rat]
    else:
        best_r = with_rat[0][0]
        pool = [r for rk, _, r in with_rat if rk == best_r]
    rng = seeded_rng(run_id, "dedup_rat", entry.get("label", ""), *seed_parts)
    if neutralize:
        cleaned_pool = []
        for r in pool:
            c, _ = neutralize_rationale(r)
            if c:
                cleaned_pool.append(c)
        if not cleaned_pool:
            return "(candidate proposed without standalone rationale)"
        return rng.choice(cleaned_pool)
    return rng.choice(pool)


def rank_tag(entry: dict) -> str:
    """Binary rank tier tag ('primary', 'secondary', or 'both') with zero headcount leakage."""
    ranks = set(entry.get("ranks") or [])
    has_p = 1 in ranks
    has_s = any(r > 1 for r in ranks)
    if has_p and has_s:
        return "primary & secondary"
    if has_p:
        return "primary"
    if has_s:
        return "secondary"
    return "candidate"


def r0_rank_scores(r0: dict[str, dict]) -> dict[str, int]:
    """Compute internal rank-weighted support scores across R0 (rank 1 = k, rank 2 = k-1, ...). Never shown to agents."""
    k_max = max((len((rec or {}).get("candidates") or []) for rec in (r0 or {}).values()), default=1)
    scores: dict[str, int] = Counter()
    for rec in (r0 or {}).values():
        if not rec or rec.get("failed"):
            continue
        for c in rec.get("candidates") or []:
            scores[c["label"]] += max(1, k_max + 1 - int(c["rank"]))
    return dict(scores)


def r0_leader(r0: dict[str, dict], run_id: str) -> str | None:
    """Deterministically pick the leading R0 option (plurality of rank-1 -> rank-weighted score -> seeded tie-break)."""
    firsts = Counter(
        rec["label"] for rec in (r0 or {}).values()
        if rec and not rec.get("failed") and rec.get("label") is not None
    )
    if not firsts:
        return None
    rscores = r0_rank_scores(r0)
    rng = seeded_rng(run_id, "r0_leader")
    jitter = {lab: rng.random() for lab in sorted(firsts)}
    return max(firsts, key=lambda lab: (firsts[lab], rscores.get(lab, 0), jitter[lab]))


def format_r0_grouped(
    r0: dict[str, dict],
    agent: str,
    agents: tuple[str, ...],
    run_id: str,
    rank_names: tuple[str, ...] = ("most likely", "next most probable"),
    own_label: str = "Your answers",
    peer_label: str = "Peer {i}",
    shuffle_peers: bool = False,
) -> str:
    """Render R0 candidates in the 'Ranked top-2, revealed' grouped format (works cleanly for k=1 too)."""
    def _fmt_rec(rec: dict | None) -> str:
        if not rec or rec.get("failed") or not rec.get("candidates"):
            return "(no valid answer)"
        cs = rec["candidates"]
        if len(cs) == 1:
            c = cs[0]
            return f'{c["label"]}. "{c["rationale"]}"' if c.get("rationale") else f'{c["label"]}.'
        parts = []
        for idx, c in enumerate(cs):
            rname = rank_names[idx] if idx < len(rank_names) else f"answer {idx + 1}"
            rat = f' "{c["rationale"]}"' if c.get("rationale") else ""
            parts.append(f"{rname}: {c['label']}.{rat}")
        return "; ".join(parts)

    others = [a for a in agents if a != agent]
    if shuffle_peers:
        seeded_rng(run_id, "grouped_peers", agent).shuffle(others)
    lines = [f"  {own_label}: {_fmt_rec(r0.get(agent))}"]
    for i, b in enumerate(others, 1):
        who = peer_label.format(i=i)
        lines.append(f"  {who}: {_fmt_rec(r0.get(b))}")
    return "\n".join(lines)


def format_revealed_r1_user(ctx: RoundCtx, agent: str) -> str:
    """Build a Round 1 user prompt matching `DebateProtocol`'s 'Ranked top-2, revealed' baseline prompt."""
    mi = ctx.cfg.get("multi_initial") or {}
    peers_cfg = ctx.cfg.get("peers") or {}
    rank_names = tuple(mi.get("rank_names", ("most likely", "next most probable")))
    own_label = mi.get("own_label", "Your answers")
    peer_label = peers_cfg.get("label") or "Peer {i}"
    shuffle = bool(peers_cfg.get("shuffle", False))
    grouped = format_r0_grouped(
        ctx.r0, agent, ctx.agents, ctx.run_id,
        rank_names=rank_names, own_label=own_label, peer_label=peer_label, shuffle_peers=shuffle,
    )
    intro = mi.get(
        "round1_intro",
        "In the previous round, every assistant, including you, gave the answer it considered most likely "
        "and its next most probable answer, each with a rationale:",
    )
    close = mi.get(
        "round1_close",
        "Verify the answers above. In the rationale, write a short verification note that identifies the single "
        "most important agreement or disagreement that affects correctness. Then give your final answer in the required format.",
    )
    return "\n\n".join([ctx.task, intro, grouped, close, ctx.fmt])


def jaccard_tokens(a: str, b: str) -> float:
    """Word-level Jaccard similarity for deterministic deduplication."""
    ta = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def short_text(val, max_chars: int = 400) -> str:
    """Clean string value trimmed safely."""
    if not isinstance(val, str):
        return ""
    s = " ".join(val.strip().split())
    return s[:max_chars] if len(s) > max_chars else s


def restricted_answer_fmt(spec: dict, allowed: list[str]) -> str:
    """Benchmark JSON instruction restricted to a specific subset of labels, preserving extra answer fields."""
    al = ", ".join(allowed)
    parts = []
    for f in spec.get("answer") or [{"name": "label", "type": "label"}, {"name": "rationale", "type": "text", "hint": "at most 60 words"}]:
        if f["type"] == "label":
            parts.append(f'"label": "<one of {al}>"')
        elif f["type"] == "enum":
            parts.append(f'"{f["name"]}": "<{"|".join(f["choices"])}>"')
        elif f["type"] == "number":
            lo, hi = f["bounds"]
            parts.append(f'"{f["name"]}": <number from {lo} to {hi}>')
        else:
            parts.append(f'"{f["name"]}": "<{f.get("hint", "text")}>"')
    return "Reply with JSON only: {" + ", ".join(parts) + "}"


def tied_leaders(history: list[dict], final_round: int) -> list[str]:
    """Return sorted labels tied for first place in `history[final_round]` (empty if no valid votes)."""
    final_votes = history[final_round] if len(history) > final_round else {}
    vals = [
        v["label"] for v in (final_votes or {}).values()
        if isinstance(v, dict) and not v.get("failed") and v.get("label")
    ]
    if not vals:
        return []
    c = Counter(vals).most_common()
    top = c[0][1]
    return sorted(lab for lab, cnt in c if cnt == top)
