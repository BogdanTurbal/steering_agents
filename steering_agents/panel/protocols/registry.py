"""Registry and YAML spec parser for Round 1+ communication protocol plugins."""
import importlib
from typing import Any

from .base import Protocol

_REGISTRY: dict[str, type[Protocol]] = {}
RESERVED_IDS = frozenset({"initial", "protocol"})


def register(name: str, *, overwrite: bool = False):
    """Class decorator registering a Protocol subclass under `name`."""
    def _wrap(cls: type[Protocol]) -> type[Protocol]:
        if not issubclass(cls, Protocol):
            raise TypeError(f"{cls!r} must subclass Protocol")
        if ":" in name or not name.strip() or name in RESERVED_IDS:
            raise ValueError(f"invalid or reserved protocol type name {name!r}")
        if not overwrite and name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"protocol {name!r} is already registered ({_REGISTRY[name]!r}); pass overwrite=True to replace")
        cls.type_name = name
        _REGISTRY[name] = cls
        return cls
    return _wrap


def list_protocols() -> list[str]:
    return sorted(_REGISTRY)


def get(type_name: str) -> type[Protocol]:
    """Resolve a registered protocol name or dynamic 'pkg.module:ClassName' import path."""
    if type_name in _REGISTRY:
        return _REGISTRY[type_name]
    if ":" in type_name:
        mod_name, cls_name = type_name.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        if not isinstance(cls, type) or not issubclass(cls, Protocol):
            raise TypeError(f"{type_name!r} is not a Protocol subclass")
        return cls
    raise ValueError(f"unknown protocol {type_name!r}; registered: {', '.join(list_protocols())}")


def parse_protocol_specs(raw: list[Any]) -> list[dict[str, Any]]:
    """Normalize YAML `protocols` entries (strings or dicts) into [{"id", "type", "params"}, ...].

    Accepted forms:
      - "debate"
      - {"type": "evidence_board", "max_per_col": 3}
      - {"id": "eb_blind", "type": "evidence_board", "params": {"max_per_col": 3}}
      - {"id": "eb_ranked", "type": "evidence_board", "max_per_col": 3, "reveal_rank_tags": True}
      - {"name": "debate", ...}  # 'name' accepted as alias for 'type' when 'type' is omitted
    """
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw or []:
        if isinstance(entry, str):
            ptype = entry
            pid = entry.split(":")[-1] if ":" in entry else entry
            params = {}
        elif isinstance(entry, dict):
            ptype = entry.get("type") or entry.get("name")
            if not ptype or not isinstance(ptype, str):
                raise ValueError(f"protocol entry needs a string 'type': {entry!r}")
            default_id = ptype.split(":")[-1] if ":" in ptype else ptype
            pid = str(entry.get("id") or default_id)
            if "params" in entry:
                if not isinstance(entry["params"], dict):
                    raise ValueError(f"protocol {pid!r}: 'params' must be a dict, got {type(entry['params']).__name__}")
                params = dict(entry["params"])
                for k, v in entry.items():
                    if k not in ("id", "type", "name", "params"):
                        params.setdefault(k, v)
            else:
                params = {k: v for k, v in entry.items() if k not in ("id", "type", "name")}
        else:
            raise ValueError(f"invalid protocol entry {entry!r}")
        if ":" in pid or not pid.strip() or pid in RESERVED_IDS:
            raise ValueError(f"protocol id {pid!r} is empty, reserved ({sorted(RESERVED_IDS)}), or contains ':'")
        if pid in seen:
            raise ValueError(f"duplicate protocol id {pid!r}; pass explicit distinct 'id' fields to run variants side by side")
        seen.add(pid)
        get(ptype)   # fail fast on unknown type
        specs.append({"id": pid, "type": ptype, "params": params})
    return specs


def build(spec_entry: dict[str, Any]) -> Protocol:
    """Instantiate a Protocol from a normalized spec entry {"id", "type", "params"}."""
    cls = get(spec_entry["type"])
    return cls(spec_entry["id"], spec_entry.get("params"))
