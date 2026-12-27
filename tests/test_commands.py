"""Tests for mirage.editor.commands (undo/redo command stack contract)."""
from __future__ import annotations

import numpy as np
import pytest

from mirage.editor.commands import (
    AddObject,
    CommandStack,
    DuplicateObject,
    RecolorObject,
    RemoveObject,
    RenameObject,
    SetVisibility,
    TransformObject,
)
from mirage.editor.scene import Scene, make_primitive


def _scene_with_box() -> tuple[Scene, str]:
    scene = Scene()
    scene.add(make_primitive("box", size=1.0, object_id="box1"))
    return scene, "box1"


def test_add_object_undo_redo_keeps_snapshot() -> None:
    scene = Scene()
    obj = make_primitive("box", size=1.0, object_id="box1")
    cmd = AddObject(obj)
    obj.position = np.array([9.0, 9.0, 9.0])  # mutate the caller's object afterwards
    stack = CommandStack()
    assert stack.do(cmd, scene) == "box1"
    assert "box1" in scene
    assert np.allclose(scene.get("box1").position, 0.0)
    assert stack.undo(scene) == "box1"
    assert "box1" not in scene
    assert stack.redo(scene) == "box1"
    assert "box1" in scene
    with pytest.raises(TypeError):
        AddObject(object())  # type: ignore[arg-type]


def test_remove_object_undo_restores_transform() -> None:
    scene, oid = _scene_with_box()
    scene.get(oid).position = np.array([1.0, 2.0, 3.0])
    stack = CommandStack()
    assert stack.do(RemoveObject(oid, scene=scene), scene) == oid
    assert oid not in scene
    assert stack.undo(scene) == oid
    assert oid in scene and np.allclose(scene.get(oid).position, [1.0, 2.0, 3.0])


def test_duplicate_object_redo_uses_same_id() -> None:
    scene, oid = _scene_with_box()
    stack = CommandStack()
    cmd = DuplicateObject(oid, scene=scene, offset=(0.5, 0.0, 0.0))
    created = stack.do(cmd, scene)
    assert created is not None and created != oid
    assert created == cmd.created_id and len(scene) == 2
    assert np.allclose(scene.get(created).position, [0.5, 0.0, 0.0])
    assert stack.undo(scene) == created
    assert created not in scene and len(scene) == 1
    assert stack.redo(scene) == created
    assert created in scene and len(scene) == 2


def test_transform_object_round_trip() -> None:
    scene, oid = _scene_with_box()
    stack = CommandStack()
    cmd = TransformObject(
        oid,
        scene=scene,
        position=(1.5, -0.5, 2.0),
        rotation=(0.0, 0.5, 0.0),
        scale=(2.0, 2.0, 2.0),
    )
    stack.do(cmd, scene)
    obj = scene.get(oid)
    assert np.allclose(obj.position, [1.5, -0.5, 2.0])
    assert np.allclose(obj.rotation, [0.0, 0.5, 0.0])
    assert np.allclose(obj.scale, [2.0, 2.0, 2.0])
    stack.undo(scene)
    assert np.allclose(obj.position, 0.0) and np.allclose(obj.scale, 1.0)
    with pytest.raises(KeyError):
        CommandStack().do(TransformObject("missing", scene=scene, position=(1, 0, 0)), scene)


def test_field_commands_undo() -> None:
    scene, oid = _scene_with_box()
    stack = CommandStack()
    stack.do(RecolorObject(oid, scene=scene, value=(1.0, 0.0, 0.5, 1.0)), scene)
    assert scene.get(oid).color == (1.0, 0.0, 0.5, 1.0)
    stack.undo(scene)
    assert scene.get(oid).color == (0.4, 0.9, 1.0, 1.0)

    stack.do(RenameObject(oid, scene=scene, value="Hero Box"), scene)
    assert scene.get(oid).name == "Hero Box"
    stack.undo(scene)
    assert scene.get(oid).name == "Box"

    stack.do(SetVisibility(oid, scene=scene, value=False), scene)
    assert scene.get(oid).visible is False
    stack.undo(scene)
    assert scene.get(oid).visible is True

    with pytest.raises(ValueError):
        RecolorObject(oid, scene=scene, value=(2.0, 0.0, 0.0, 1.0))
    with pytest.raises(TypeError):
        RenameObject(oid, scene=scene, value=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SetVisibility(oid, scene=scene, value=1)  # type: ignore[arg-type]


def test_stack_history_branching_and_depth() -> None:
    scene, oid = _scene_with_box()
    stack = CommandStack(max_depth=2)
    stack.do(RenameObject(oid, scene=scene, value="A"), scene)
    stack.do(SetVisibility(oid, scene=scene, value=False), scene)
    stack.do(RecolorObject(oid, scene=scene, value=(0.0, 0.0, 0.0, 1.0)), scene)
    assert len(stack.history) == 2  # oldest command dropped
    assert stack.undo(scene) == oid
    assert stack.can_redo
    # A new command clears the redo branch.
    stack.do(RenameObject(oid, scene=scene, value="B"), scene)
    assert not stack.can_redo
    assert stack.redo(scene) is None
    assert stack.history[-1] == "RenameObject box1"

    empty = CommandStack()
    assert empty.undo(scene) is None and empty.redo(scene) is None
    with pytest.raises(ValueError):
        CommandStack(max_depth=0)
    with pytest.raises(ValueError):
        CommandStack(max_depth=True)  # type: ignore[arg-type]


def test_failed_command_is_not_pushed() -> None:
    scene, _ = _scene_with_box()
    stack = CommandStack()
    with pytest.raises(KeyError):
        stack.do(RemoveObject("missing"), scene)
    assert not stack.can_undo and not stack.history


def test_stack_clear() -> None:
    scene, oid = _scene_with_box()
    stack = CommandStack()
    stack.do(RenameObject(oid, scene=scene, value="X"), scene)
    stack.undo(scene)
    stack.clear()
    assert not stack.can_undo and not stack.can_redo
