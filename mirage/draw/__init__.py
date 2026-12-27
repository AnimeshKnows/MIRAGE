"""MIRAGE draw package: 2D stroke capture, RDP simplification, extrude/revolve meshes.

Names are loaded lazily (PEP 562), so `import mirage.draw` is instant and trimesh
is only imported when a geometry name is first used.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, List

_EXPORTS = {
    "Stroke": ".stroke",
    "StrokeCapture": ".stroke",
    "rdp": ".simplify",
    "simplify_stroke": ".simplify",
    "simplify_path": ".simplify",
    "extrude_stroke": ".geometry",
    "revolve_stroke": ".geometry",
    "stroke_to_mesh": ".geometry",
    "prepare_polygon": ".geometry",
    "triangulate_polygon": ".geometry",
}

__all__ = sorted(_EXPORTS)

if TYPE_CHECKING:  # for editors and type checkers only, never executed at runtime
    from .geometry import (
        extrude_stroke,
        prepare_polygon,
        revolve_stroke,
        stroke_to_mesh,
        triangulate_polygon,
    )
    from .simplify import rdp, simplify_path, simplify_stroke
    from .stroke import Stroke, StrokeCapture


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value  # cache so __getattr__ runs once per name
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
