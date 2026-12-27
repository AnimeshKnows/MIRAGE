"""MIRAGE storage package: per-user profiles and recordings.

Names are loaded lazily (PEP 562), so `import mirage.storage` does not pull in
numpy or the recorder until ProfileStore is first used.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, List

_EXPORTS = {
    "ProfileStore": ".profiles",
}

__all__ = sorted(_EXPORTS)

if TYPE_CHECKING:  # for editors and type checkers only, never executed at runtime
    from .profiles import ProfileStore


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value  # cache so __getattr__ runs once per name
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
