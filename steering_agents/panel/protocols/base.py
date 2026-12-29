"""Base interface and canonical Round-0 data contract for Round 1+ communication protocols.

Every Round 1+ protocol is an independent plugin consuming normalized Round-0 outputs (`R0Record`) without mutating
Round 0 prompts, sampling, or inputs. See docs/communication_protocols.md for the full design.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ...mas import Call
from .. import spec as S


@dataclass(frozen=True)
class RoundCtx:
    """Isolated snapshot context passed to a Protocol plugin on each Round 1+ step.

    Nested dicts (`r0`, `history`, `cfg`, `item_input`) are deep-copied per step with oracle provenance and
    unauthorized `_think` fields stripped so one protocol can never mutate or leak state into another.
    `history` is indexed by round `0..r-1` (length `r`): `history[0]` is Round 0 and `history[k]` is round `k`'s
    primary voting results (or `{}` if round `k` had no primary votes).
    """
    run_id: str
    task: str                        # rendered task text (from item INPUT only — never gold/meta)
    spec: dict                       # benchmark spec
    cfg: dict                        # sanitized experiment config (oracle provenance removed)
    fmt: str                         # default benchmark answer_instruction(spec)
    agents: tuple[str, ...]          # ("a1", ..., "aN")
    base_systems: dict[str, str]     # Round-0 system prompts (read-only; protocols must not mutate R0)
    r0: dict[str, dict]              # normalized R0Records keyed by agent id
    history: list[dict[str, dict]]   # round-indexed [r0, r1_votes_or_empty, ..., r_{r-1}_votes_or_empty]
    state: dict                      # per-run proto_state for this protocol
    item_input: dict = field(default_factory=dict)  # structured item INPUT only (e.g. stem + options; never gold/meta)


def normalize_r0(raw_r0: dict[str, dict], spec: dict, include_think: bool = False) -> dict[str, dict]:
    """Normalize any Round-0 output (1-answer, multi_initial ranked top-k, variable-k, failed) into canonical R0Records.

    Only fields explicitly declared in `spec['answer']` are copied into `extra`; provenance metadata (e.g. oracle flags,
    gold, item meta) is never copied into R0Record.
    """
    labels = spec.get("labels") or []
    allowed_extra = {f["name"] for f in (spec.get("answer") or []) if f.get("name") not in ("label", "rationale")}
    out = {}
    for agent, ans in (raw_r0 or {}).items():
        if not ans or ans.get("failed"):
            out[agent] = {
                "candidates": [],
                "failed": True,
                "think": None,
                "label": None,
                "rationale": "",
            }
            continue
        cands = []
        if isinstance(ans.get("answers"), list) and ans["answers"]:
            seen = set()
            for item in ans["answers"]:
                if not isinstance(item, dict) or "label" not in item:
                    continue
                lab = S._norm_label(item.get("label"), labels) if labels else item.get("label")
                if lab is None or lab in seen:
                    continue
                seen.add(lab)
                extra = {k: item[k] for k in allowed_extra if k in item}
                rat_raw = item.get("rationale")
                cands.append({
                    "label": lab,
                    "rank": len(cands) + 1,
                    "rationale": rat_raw.strip() if isinstance(rat_raw, str) else "",
                    "extra": extra,
                })
        elif "label" in ans and ans["label"] is not None:
            lab = S._norm_label(ans.get("label"), labels) if labels else ans.get("label")
            if lab is not None:
                extra = {k: ans[k] for k in allowed_extra if k in ans}
                rat_raw = ans.get("rationale")
                cands.append({
                    "label": lab,
                    "rank": 1,
                    "rationale": rat_raw.strip() if isinstance(rat_raw, str) else "",
                    "extra": extra,
                })
        if not cands:
            out[agent] = {
                "candidates": [],
                "failed": True,
                "think": None,
                "label": None,
                "rationale": "",
            }
            continue
        out[agent] = {
            "candidates": cands,
            "failed": False,
            "think": ans.get("_think") if include_think else None,
            "label": cands[0]["label"],
            "rationale": cands[0]["rationale"],
        }
    return out


def unique_candidates(r0: dict[str, dict]) -> dict[str, dict]:
    """Deduplicate normalized R0Records by option label (preserving insertion order across agents/ranks).

    Returns {label: {"label", "rationales", "ranks", "endorsements", "best_rank", "count", "agents"}}.
    Protocols that hide popularity should explicitly ignore `count` and `agents`.
    """
    pool = {}
    for agent, rec in (r0 or {}).items():
        if not rec or rec.get("failed"):
            continue
        for c in rec.get("candidates") or []:
            lab = c["label"]
            entry = pool.setdefault(lab, {
                "label": lab,
                "rationales": [],
                "ranks": [],
                "endorsements": [],
                "best_rank": c["rank"],
                "count": 0,
                "agents": [],
            })
            rat = c.get("rationale") or ""
            if rat:
                entry["rationales"].append(rat)
            entry["ranks"].append(c["rank"])
            entry["endorsements"].append({"agent": agent, "rank": c["rank"], "rationale": rat})
            if c["rank"] < entry["best_rank"]:
                entry["best_rank"] = c["rank"]
            entry["count"] += 1
            entry["agents"].append(agent)
    return pool


def max_r0_k(r0: dict[str, dict]) -> int:
    """Maximum number of ranked candidates proposed by any agent in Round 0 (0 if all failed)."""
    return max((len((rec or {}).get("candidates") or []) for rec in (r0 or {}).values()), default=0)


class Protocol(ABC):
    """Abstract base class for pluggable Round 1+ communication protocols."""
    type_name: str = ""
    needs_think: bool = False
    default_orchestrator_policy: str = "default"
    may_require_orchestrator: bool = False

    def __init__(self, proto_id: str, params: dict[str, Any] | None = None):
        self.id = proto_id
        self.params = dict(params or {})

    @property
    def has_native_decision(self) -> bool:
        """True when this protocol overrides decide() to produce an authoritative `dec:<id>` readout."""
        return type(self).decide is not Protocol.decide

    def validate(self, cfg: dict) -> None:
        """Fail-fast config validation called during spec.load_experiment() (raises ValueError on invalid config)."""
        if "rounds" in self.params:
            if int(self.params["rounds"]) < 0:
                raise ValueError(f"protocol {self.id}: rounds must be >= 0")

    def requires_think(self, cfg: dict) -> bool:
        """Whether Runner should pass private reasoning (`_think`) to this protocol."""
        return bool(self.needs_think)

    def n_rounds(self, cfg: dict) -> int:
        """Number of Round 1+ rounds executed by this protocol (default: cfg['rounds'])."""
        return int(self.params.get("rounds", cfg["rounds"]))

    def orchestrator_policy(self, state: dict, history: list[dict], cfg: dict) -> str:
        """Per-protocol orchestrator execution policy: 'default' | 'always' | 'never' | 'on_tie'.

        'default': run `orch:<id>` iff cfg['orchestrator']['enabled'] (exact legacy behavior).
        'never':   suppress `orch:<id>` even if another protocol enabled orchestrator globally.
        'on_tie':  run `orch:<id>` only when final-round votes have no strict plurality winner.
        'always':  run `orch:<id>` whenever cfg['orchestrator']['enabled'].
        """
        return str(self.params.get("orchestrator_policy", self.default_orchestrator_policy))

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        """Initialize deterministic per-run state from normalized Round 0."""
        return {}

    def subphases(self, r: int, cfg: dict) -> list[str]:
        """Ordered subphase names within Round r (1..n_rounds).

        "" represents the round's primary voting phase (`rev:<id>`). Any non-empty string `s` runs as
        `rev:<id>:<s>` (auxiliary work phase).
        """
        return [""]

    @abstractmethod
    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        """Build LLM Call objects for (run, round r, subphase). Return [] to skip this step for this run.

        Optional per-call routing hints in `call.info`:
          - `model_slot`: 'base' (force unperturbed base weights) or 'a1'..'aN' (use that thicket member's weights)
          - `sampling`:   dict overriding engine sampling for this specific call (e.g. {'temperature': 1.0})
        """

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        """Parse an LLM reply for a call produced by this protocol (default: benchmark answer parser)."""
        return S.parse_answer(ctx.spec, text)

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        """Parse the `orch:<id>` tie-break reply (override to restrict judge output to legal finalists)."""
        return S.parse_answer(ctx.spec, text)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        """Deterministically update proto_state after a subphase completes (must be pure for resume replay).

        `ctx.history` contains rounds `0..r-1`; current subphase outputs are passed in `results`.
        """
        return state

    def decide(self, state: dict, history: list[dict], orch: dict | None, ctx: RoundCtx) -> dict | None:
        """Optional protocol-native final decision ({"label": ..., ...}) saved as phase `dec:<id>`.

        Return None when the protocol uses standard voting aggregators (`plurality`, `vote_then_judge`, etc.).
        """
        return None

    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        """Optional custom text passed into orchestrator `{answers}` for `orch:<id>` (None = default member list)."""
        return None

    def readout_task(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        """Optional custom task text for `orch:<id>` (e.g. finalist-only subset via render_subset; None = full ctx.task)."""
        return None

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        """Optional custom JSON format instruction for `orch:<id>` (e.g. restricted finalists; None = ctx.fmt)."""
        return None

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        """Estimated prompt-token overhead above Round 0 (feeds run_panel.py --max-num-seqs auto)."""
        return 150 + max(0, n_agents - 1) * 120
