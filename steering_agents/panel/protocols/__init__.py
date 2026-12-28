"""Pluggable Round 1+ communication protocol registry for steering_agents.panel."""
from .base import Protocol, RoundCtx, max_r0_k, normalize_r0, unique_candidates
from .registry import build, get, list_protocols, parse_protocol_specs, register
from . import builtins as _builtins  # noqa: F401  (registers 'debate' and 'independent')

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
