"""Undoable editor commands and a bounded command stack.

Every command captures deep snapshots of the affected Object3D state at creation
time (or lazily on first execute when built from an id alone), so undo restores
exact state and redo re-creates objects with their original ids.

Self-test: python -m mirage.editor.commands
"""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import numpy as np

from .scene import Object3D, Scene

Vec3 = Union[Sequence[float], np.ndarray]
TransformState = Union[Object3D, Dict[str, Vec3], Sequence[Vec3]]
Target = Union[str, Object3D]


@runtime_checkable
class Command(Protocol):
    """A reversible action applied to a Scene; returns the affected object id."""

    def execute(self, scene: Scene) -> Optional[str]: ...

    def undo(self, scene: Scene) -> Optional[str]: ...


def _vec3(value: Vec3, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr.copy()


def _transform_dict(state: TransformState) -> Dict[str, np.ndarray]:
    if isinstance(state, Object3D):
        return {
            "position": state.position.copy(),
            "rotation": state.rotation.copy(),
            "scale": state.scale.copy(),
        }
    if isinstance(state, dict):
        return {k: _vec3(state[k], k) for k in ("position", "rotation", "scale")}
    if len(state) != 3:
        raise ValueError(f"transform state must have 3 vectors, got {len(state)}")
    return {
        "position": _vec3(state[0], "position"),
        "rotation": _vec3(state[1], "rotation"),
        "scale": _vec3(state[2], "scale"),
    }


def _id_of(target: Target) -> str:
    if isinstance(target, Object3D):
        return target.id
    if isinstance(target, str):
        return target
    raise TypeError(f"target must be an Object3D or id str, got {type(target).__name__}")


def _snapshot_of(target: Union[Object3D, Scene, None], obj_id: str) -> Optional[Object3D]:
    if isinstance(target, Object3D):
        if target.id != obj_id:
            raise ValueError("target object id does not match scene id")
        return target.copy()
    if isinstance(target, Scene):
        obj = target.get(obj_id)
        if obj is None:
            raise KeyError(f"no object with id {obj_id!r} in scene")
        return obj.copy()
    return None


def _label(cmd: Command) -> str:
    return str(getattr(cmd, "label", type(cmd).__name__))


class AddObject:
    """Add an object snapshot to the scene; undo removes it by id."""

    def __init__(self, obj: Object3D) -> None:
        if not isinstance(obj, Object3D):
            raise TypeError(f"expected Object3D, got {type(obj).__name__}")
        self.object_id = obj.id
        self._snapshot = obj.copy()
        self.label = f"Add {obj.name}"

    def execute(self, scene: Scene) -> str:
        scene.add(self._snapshot.copy())
        return self.object_id

    def undo(self, scene: Scene) -> str:
        scene.remove(self.object_id)
        return self.object_id


class RemoveObject:
    """Remove an object, keeping a snapshot so undo restores it with the same id.

    Can be built from an Object3D, from (id, scene), or from an id alone (in which
    case the snapshot is captured on first execute).
    """

    def __init__(self, target: Target, scene: Optional[Scene] = None) -> None:
        if isinstance(target, Scene) and isinstance(scene, str):
            target, scene = scene, target  # allow RemoveObject(scene, id)
        self.object_id = _id_of(target)
        self._snapshot = _snapshot_of(target, self.object_id) if scene is None else _snapshot_of(scene, self.object_id)
        self.label = f"Remove {self._snapshot.name if self._snapshot is not None else self.object_id}"

    def execute(self, scene: Scene) -> str:
        if self._snapshot is None:
            obj = scene.get(self.object_id)
            if obj is None:
                raise KeyError(f"no object with id {self.object_id!r} in scene")
            self._snapshot = obj.copy()
            self.label = f"Remove {self._snapshot.name}"
        scene.remove(self.object_id)
        return self.object_id

    def undo(self, scene: Scene) -> str:
        if self._snapshot is None:
            raise RuntimeError("RemoveObject.undo() called before execute() captured a snapshot")
        scene.add(self._snapshot.copy())
        return self.object_id


class DuplicateObject:
    """Duplicate an object with a new id and offset; undo removes the duplicate.

    The generated duplicate id is fixed on first execute so redo restores the same id.
    """

    def __init__(
        self,
        target: Target,
        scene: Optional[Scene] = None,
        *,
        offset: Vec3 = (0.5, 0.0, 0.0),
        name_suffix: str = " Copy",
        new_id: Optional[str] = None,
    ) -> None:
        if isinstance(target, Scene) and isinstance(scene, str):
            target, scene = scene, target  # allow DuplicateObject(scene, id, ...)
        self.object_id = _id_of(target)
        self._snapshot = _snapshot_of(target, self.object_id) if scene is None else _snapshot_of(scene, self.object_id)
        self._offset = _vec3(offset, "offset")
        self._name_suffix = str(name_suffix)
        self.created_id = new_id
        self.label = f"Duplicate {self._snapshot.name if self._snapshot is not None else self.object_id}"

    def execute(self, scene: Scene) -> str:
        if self._snapshot is None:
            obj = scene.get(self.object_id)
            if obj is None:
                raise KeyError(f"no object with id {self.object_id!r} in scene")
            self._snapshot = obj.copy()
            self.label = f"Duplicate {self._snapshot.name}"
        if self.created_id is None:
            self.created_id = scene.next_id(self._snapshot.kind or "obj")
        dup = self._snapshot.copy()
        dup.id = self.created_id
        dup.name = f"{self._snapshot.name}{self._name_suffix}"
        dup.position = self._snapshot.position + self._offset
        scene.add(dup)
        return self.created_id

    def undo(self, scene: Scene) -> str:
        if self.created_id is None:
            raise RuntimeError("DuplicateObject.undo() called before execute()")
        scene.remove(self.created_id)
        return self.created_id


class TransformObject:
    """Store before/after (position, rotation, scale) snapshots and apply them.

    Constructors:
        TransformObject(obj_id, before, after)
        TransformObject(obj_id, before=..., position=..., rotation=..., scale=...)
        TransformObject(scene, obj_id, position=..., rotation=..., scale=...)
        TransformObject(obj_id, scene=scene, position=..., rotation=..., scale=...)

    before/after accept an Object3D, a dict with position/rotation/scale keys,
    or a 3-element sequence (position, rotation, scale).
    """

    def __init__(
        self,
        target: Union[Target, Scene],
        before: Optional[Union[TransformState, str]] = None,
        after: Optional[TransformState] = None,
        *,
        scene: Optional[Scene] = None,
        position: Optional[Vec3] = None,
        rotation: Optional[Vec3] = None,
        scale: Optional[Vec3] = None,
        label: Optional[str] = None,
    ) -> None:
        if isinstance(target, Scene):
            if scene is not None:
                raise ValueError("scene given both positionally and as keyword")
            scene = target
            if not isinstance(before, str):
                raise ValueError("when target is a Scene, the second argument must be an object id")
            target, before = before, None

        self.object_id = _id_of(target)
        src = _snapshot_of(target, self.object_id)
        current = _snapshot_of(scene, self.object_id) if scene is not None else None

        if before is not None:
            self.before = _transform_dict(before)  # type: ignore[arg-type]
        elif current is not None:
            self.before = _transform_dict(current)
        elif src is not None and after is not None:
            self.before = _transform_dict(src)
        else:
            raise ValueError("before transform (or scene) is required")

        if after is not None:
            self.after = _transform_dict(after)
        elif position is not None or rotation is not None or scale is not None:
            self.after = {k: v.copy() for k, v in self.before.items()}
            if position is not None:
                self.after["position"] = _vec3(position, "position")
            if rotation is not None:
                self.after["rotation"] = _vec3(rotation, "rotation")
            if scale is not None:
                self.after["scale"] = _vec3(scale, "scale")
        elif src is not None and current is not None:
            self.after = _transform_dict(src)
        else:
            raise ValueError("after transform (or new position/rotation/scale) is required")

        self.label = label or f"Transform {self.object_id}"

    def _apply(self, scene: Scene, state: Dict[str, np.ndarray]) -> str:
        obj = scene.get(self.object_id)
        if obj is None:
            raise KeyError(f"no object with id {self.object_id!r} in scene")
        obj.position = state["position"].copy()
        obj.rotation = state["rotation"].copy()
        obj.scale = state["scale"].copy()
        return self.object_id

    def execute(self, scene: Scene) -> str:
        return self._apply(scene, self.after)

    def undo(self, scene: Scene) -> str:
        return self._apply(scene, self.before)


class _FieldCommand:
    """Base for single-attribute edits, storing before/after snapshots."""

    attribute: str

    def __init__(
        self,
        target: Union[Target, Scene],
        value: Any = None,
        before: Any = None,
        *,
        scene: Optional[Scene] = None,
        label: Optional[str] = None,
    ) -> None:
        # Distinguish (scene, obj_id, value) from (obj_id, value)
        if isinstance(target, Scene):
            if scene is not None:
                raise ValueError("scene given both positionally and as keyword")
            scene = target
            target, value, before = value, before, None

        self.object_id = _id_of(target)
        src = _snapshot_of(target, self.object_id)
        current = _snapshot_of(scene, self.object_id) if scene is not None else None
        if current is None:
            current = src

        if before is None:
            if current is None:
                raise ValueError(f"before {self.attribute} (or scene) is required")
            before = getattr(current, self.attribute)
        self.before = self._normalize(before)
        self.after = self._normalize(value)
        self.label = label or f"{type(self).__name__} {self.object_id}"

    @staticmethod
    def _normalize(value: Any) -> Any:
        return value

    def execute(self, scene: Scene) -> str:
        obj = scene.get(self.object_id)
        if obj is None:
            raise KeyError(f"no object with id {self.object_id!r} in scene")
        setattr(obj, self.attribute, self._normalize(self.after))
        return self.object_id

    def undo(self, scene: Scene) -> str:
        obj = scene.get(self.object_id)
        if obj is None:
            raise KeyError(f"no object with id {self.object_id!r} in scene")
        setattr(obj, self.attribute, self._normalize(self.before))
        return self.object_id


class RecolorObject(_FieldCommand):
    """Change an object's RGBA color with undoable before/after snapshots."""

    attribute = "color"

    @staticmethod
    def _normalize(value: Sequence[float]) -> Tuple[float, float, float, float]:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (4,) or not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError(f"color must be four finite values in 0..1, got {value!r}")
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


class RenameObject(_FieldCommand):
    """Change an object's display name with undoable before/after snapshots."""

    attribute = "name"

    @staticmethod
    def _normalize(value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError(f"name must be str, got {type(value).__name__}")
        return value


class SetVisibility(_FieldCommand):
    """Toggle an object's visibility with undoable before/after snapshots."""

    attribute = "visible"

    @staticmethod
    def _normalize(value: Any) -> bool:
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"visible must be bool, got {type(value).__name__}")
        return bool(value)


class CommandStack:
    """Bounded undo/redo stack of Command objects."""

    def __init__(self, max_depth: Optional[int] = 100) -> None:
        if max_depth is not None and (not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth <= 0):
            raise ValueError("max_depth must be a positive int or None")
        self.max_depth = max_depth
        self._undo: List[Command] = []
        self._redo: List[Command] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def history(self) -> List[str]:
        """Labels of executed commands, oldest first."""
        return [_label(cmd) for cmd in self._undo]

    def do(self, cmd: Command, scene: Scene) -> Optional[str]:
        """Execute cmd, drop the redo branch, and enforce max_depth."""
        affected = cmd.execute(scene)
        self._undo.append(cmd)
        if self.max_depth is not None and len(self._undo) > self.max_depth:
            del self._undo[:len(self._undo) - self.max_depth]
        self._redo.clear()
        return affected

    def undo(self, scene: Scene) -> Optional[str]:
        """Undo the most recent command, or return None if the stack is empty."""
        if not self._undo:
            return None
        cmd = self._undo.pop()
        affected = cmd.undo(scene)
        self._redo.append(cmd)
        return affected

    def redo(self, scene: Scene) -> Optional[str]:
        """Re-execute the most recently undone command, or return None."""
        if not self._redo:
            return None
        cmd = self._redo.pop()
        affected = cmd.execute(scene)
        self._undo.append(cmd)
        return affected

    def clear(self) -> None:
        """Clear undo and redo stacks."""
        self._undo.clear()
        self._redo.clear()


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    from .scene import make_primitive

    scene = Scene()
    stack = CommandStack(max_depth=10)

    # AddObject: exact id and mesh restored on undo/redo
    obj = make_primitive("box", size=1.0, color=(0.2, 0.4, 0.6, 1.0), object_id="box_1")
    obj.metadata["tag"] = "orig"
    check("protocol conformance", isinstance(AddObject(obj), Command))
    check("AddObject.do", stack.do(AddObject(obj), scene) == "box_1" and len(scene) == 1)
    check("undo returns id", stack.undo(scene) == "box_1" and len(scene) == 0)
    check("redo restores same id and snapshot",
          stack.redo(scene) == "box_1"
          and scene.get("box_1") is not None
          and scene.get("box_1").color == obj.color
          and scene.get("box_1").metadata["tag"] == "orig"
          and np.array_equal(scene.get("box_1").mesh.vertices, obj.mesh.vertices))

    # TransformObject
    before = (obj.position.copy(), obj.rotation.copy(), obj.scale.copy())
    target_pos = np.array([1.5, -2.0, 0.25])
    tr = TransformObject("box_1", before=before, position=target_pos)
    check("TransformObject.do", stack.do(tr, scene) == "box_1"
          and np.allclose(scene.get("box_1").position, target_pos))
    check("TransformObject.undo", stack.undo(scene) == "box_1"
          and np.allclose(scene.get("box_1").position, before[0]))
    check("TransformObject.redo", stack.redo(scene) == "box_1"
          and np.allclose(scene.get("box_1").position, target_pos))

    # RecolorObject / RenameObject / SetVisibility
    new_color = (1.0, 0.0, 0.5, 0.9)
    stack.do(RecolorObject("box_1", new_color, scene=scene), scene)
    check("RecolorObject", scene.get("box_1").color == new_color)
    stack.do(RenameObject("box_1", "Renamed", scene=scene), scene)
    check("RenameObject", scene.get("box_1").name == "Renamed")
    stack.do(SetVisibility("box_1", False, scene=scene), scene)
    check("SetVisibility", scene.get("box_1").visible is False)
    for expected_color, expected_name, expected_vis in [
        (obj.color, "Renamed", True),
        (obj.color, obj.name, True),
        (obj.color, obj.name, True),
    ]:
        stack.undo(scene)
    o = scene.get("box_1")
    check("field command undo chain", o.color == expected_color and o.name == expected_name
          and o.visible == expected_vis)
    stack.redo(scene)
    stack.redo(scene)
    stack.redo(scene)
    o = scene.get("box_1")
    check("field command redo chain", o.color == new_color and o.name == "Renamed" and o.visible is False)
    stack.undo(scene)
    stack.undo(scene)
    stack.undo(scene)

    # DuplicateObject: id fixed across undo/redo
    dup_cmd = DuplicateObject("box_1", scene=scene, offset=(2.0, 0.0, 0.0))
    dup_id = stack.do(dup_cmd, scene)
    check("DuplicateObject created new id", dup_id != "box_1" and len(scene) == 2)
    dup = scene.get(dup_id)
    check("DuplicateObject offset and name",
          np.allclose(dup.position, scene.get("box_1").position + np.array([2.0, 0.0, 0.0]))
          and dup.name == f"{scene.get('box_1').name} Copy")
    stack.undo(scene)
    check("DuplicateObject undo", len(scene) == 1 and scene.get(dup_id) is None)
    stack.redo(scene)
    check("DuplicateObject redo restores same id",
          len(scene) == 2 and scene.get(dup_id) is not None
          and np.array_equal(scene.get(dup_id).mesh.vertices, dup.mesh.vertices))

    # RemoveObject: exact id and full state restored on undo
    mesh_copy = scene.get("box_1").mesh.copy()
    rem = RemoveObject("box_1", scene)
    check("RemoveObject.do", stack.do(rem, scene) == "box_1" and scene.get("box_1") is None)
    check("RemoveObject.undo", stack.undo(scene) == "box_1"
          and scene.get("box_1") is not None
          and np.array_equal(scene.get("box_1").mesh.vertices, mesh_copy.vertices))
    check("RemoveObject.redo", stack.redo(scene) == "box_1" and scene.get("box_1") is None)
    stack.undo(scene)

    # History, depth, branch clearing, clear()
    check("history labels", len(stack.history) == len([c for c in stack._undo])
          and all(isinstance(s, str) for s in stack.history))
    stack.undo(scene)
    n_before_branch = len(stack._undo)
    stack.do(RecolorObject("box_1", (0.1, 0.2, 0.3, 1.0), scene=scene), scene)
    check("new command clears redo", not stack.can_redo and len(stack._undo) == n_before_branch + 1)

    small = CommandStack(max_depth=2)
    s2 = Scene()
    small.do(AddObject(make_primitive("box", object_id="s1")), s2)
    small.do(AddObject(make_primitive("box", object_id="s2")), s2)
    small.do(AddObject(make_primitive("box", object_id="s3")), s2)
    check("max_depth enforced", len(small._undo) == 2 and len(s2) == 3)
    check("empty undo/redo return None", CommandStack().undo(s2) is None and CommandStack().redo(s2) is None)
    small.clear()
    check("clear", not small.can_undo and not small.can_redo and small.history == [])

    # Lazy snapshot construction from id alone, and alternate constructor forms
    s3 = Scene()
    p = make_primitive("sphere", object_id="sp")
    s3.add(p)
    lazy = RemoveObject("sp")
    check("lazy RemoveObject", lazy.execute(s3) == "sp" and lazy.undo(s3) == "sp" and s3.get("sp") is not None)
    alt = TransformObject(s3, "sp", position=[3.0, 4.0, 5.0])
    check("TransformObject(scene, id, ...) form", alt.execute(s3) == "sp"
          and np.allclose(s3.get("sp").position, [3.0, 4.0, 5.0])
          and alt.undo(s3) == "sp" and np.allclose(s3.get("sp").position, p.position))
    alt2 = RecolorObject(s3, "sp", (0.9, 0.1, 0.2, 1.0))
    check("RecolorObject(scene, id, color) form", alt2.execute(s3) == "sp"
          and s3.get("sp").color == (0.9, 0.1, 0.2, 1.0)
          and alt2.undo(s3) == "sp" and s3.get("sp").color == p.color)

    # validation
    invalid = {
        "bad max_depth": lambda: CommandStack(0),
        "bad color": lambda: RecolorObject("sp", (2.0, 0.0, 0.0, 1.0), scene=s3),
        "bad transform": lambda: TransformObject("sp", position=[float("nan"), 0, 0], scene=s3),
        "bad visibility": lambda: SetVisibility("sp", 1, scene=s3),
    }
    for label, fn in invalid.items():
        try:
            fn()
            check(label, False)
        except (ValueError, TypeError):
            check(label, True)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
