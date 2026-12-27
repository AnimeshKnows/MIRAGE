"""MIRAGE editor package: headless 3D scene graph, selection, snapping, commands, and export.

Names are loaded lazily (PEP 562), so `import mirage.editor` is instant and does not
pull in trimesh until one of its names is first used.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, List

_EXPORTS = {
    "DEFAULT_COLOR": ".scene",
    "PRIMITIVE_KINDS": ".scene",
    "Object3D": ".scene",
    "Scene": ".scene",
    "make_primitive": ".scene",
    "Selection": ".selection",
    "selected_objects": ".selection",
    "selection_bounds": ".selection",
    "snap_value": ".snapping",
    "snap_point": ".snapping",
    "snap_angle": ".snapping",
    "snap_position": ".snapping",
    "snap_scale": ".snapping",
    "snap_rotation": ".snapping",
    "Command": ".commands",
    "CommandStack": ".commands",
    "AddObject": ".commands",
    "RemoveObject": ".commands",
    "DuplicateObject": ".commands",
    "TransformObject": ".commands",
    "RecolorObject": ".commands",
    "RenameObject": ".commands",
    "SetVisibility": ".commands",
    "SUPPORTED_FORMATS": ".exporter",
    "scene_to_trimesh": ".exporter",
    "export_scene": ".exporter",
    "export_glb": ".exporter",
    "export_obj": ".exporter",
    "TransformMode": ".transform",
    "TransformPreview": ".transform",
    "GestureTransformController": ".transform",
    "wrist_point": ".transform",
    "pinch_point": ".transform",
}

__all__ = sorted(_EXPORTS)

if TYPE_CHECKING:  # for editors and type checkers only, never executed at runtime
    from .commands import (
        AddObject,
        Command,
        CommandStack,
        DuplicateObject,
        RecolorObject,
        RemoveObject,
        RenameObject,
        SetVisibility,
        TransformObject,
    )
    from .exporter import (
        SUPPORTED_FORMATS,
        export_glb,
        export_obj,
        export_scene,
        scene_to_trimesh,
    )
    from .scene import DEFAULT_COLOR, PRIMITIVE_KINDS, Object3D, Scene, make_primitive
    from .selection import Selection, selected_objects, selection_bounds
    from .snapping import (
        snap_angle,
        snap_point,
        snap_position,
        snap_rotation,
        snap_scale,
        snap_value,
    )
    from .transform import (
        GestureTransformController,
        TransformMode,
        TransformPreview,
        pinch_point,
        wrist_point,
    )


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value  # cache so __getattr__ runs once per name
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
