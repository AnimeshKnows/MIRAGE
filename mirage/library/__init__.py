"""MIRAGE model library: static catalog, fuzzy search, and model loading.

Names are loaded lazily (PEP 562), so `import mirage.library` is instant and
heavy dependencies (trimesh, rapidfuzz) are imported only when needed.

External CC0 model files can be added to ``data/library/index.json`` by setting
an entry's ``path`` (relative to the library root or absolute) and recording
``source``/``license`` metadata. Entries without ``path`` may use a procedural
``generator``.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, List

_EXPORTS = {
    "ModelEntry": ".index",
    "ModelIndex": ".index",
    "SCHEMA_VERSION": ".index",
    "SearchResult": ".search",
    "search": ".search",
    "filter_by_tag": ".search",
    "suggest_tags": ".search",
    "ModelLoadError": ".loader",
    "SUPPORTED_EXTENSIONS": ".loader",
    "normalize_mesh": ".loader",
    "load_model": ".loader",
    "load_entry": ".loader",
}

__all__ = sorted(_EXPORTS)

if TYPE_CHECKING:
    from .index import ModelEntry, ModelIndex, SCHEMA_VERSION
    from .loader import (
        ModelLoadError,
        SUPPORTED_EXTENSIONS,
        load_entry,
        load_model,
        normalize_mesh,
    )
    from .search import SearchResult, filter_by_tag, search, suggest_tags


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value  # cache so __getattr__ runs once per name
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
