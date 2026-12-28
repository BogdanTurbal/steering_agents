"""Pluggable Round 1+ communication protocol registry for steering_agents.panel."""
from .base import Protocol, RoundCtx, max_r0_k, normalize_r0, unique_candidates
from .registry import build, get, list_protocols, parse_protocol_specs, register
from . import builtins as _builtins                      # noqa: F401  (debate, independent)
from . import blind_lab as _blind_lab                    # noqa: F401  (blind_lab)
from . import corridor_consults as _corridor_consults    # noqa: F401  (corridor_consults)
from . import courtroom as _courtroom                    # noqa: F401  (courtroom)
from . import dissent_hearing as _dissent_hearing        # noqa: F401  (dissent_hearing)
from . import evidence_board as _evidence_board          # noqa: F401  (evidence_board)
from . import independent_audit as _independent_audit    # noqa: F401  (independent_audit)
from . import mm_conference as _mm_conference            # noqa: F401  (mm_conference)
from . import pairwise_tournament as _pairwise_tournament  # noqa: F401 (pairwise_tournament)
from . import ranked_ballot as _ranked_ballot            # noqa: F401  (ranked_ballot)
from . import sealed_appeals as _sealed_appeals          # noqa: F401  (sealed_appeals)

__all__ = [
    "Protocol",
    "RoundCtx",
    "normalize_r0",
    "unique_candidates",
    "max_r0_k",
    "register",
    "get",
    "build",
    "list_protocols",
    "parse_protocol_specs",
]
