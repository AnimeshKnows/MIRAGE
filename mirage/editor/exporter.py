"""Export the editor Scene to GLB or OBJ using trimesh.

World transforms are baked into each mesh's vertices; Object3D.color is applied as
byte RGBA vertex colors. Writes are atomic: payload goes to a '.tmp' sibling first
and is then os.replace()d onto the destination.

Self-test: python -m mirage.editor.exporter
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import List, Union

import numpy as np
import trimesh

from .scene import Scene
from .selection import selected_objects

SUPPORTED_FORMATS = (".glb", ".obj")
PathLike = Union[str, os.PathLike[str]]


def _vertex_colors(mesh: trimesh.Trimesh, color: tuple[float, float, float, float]) -> np.ndarray:
    rgba = np.round(np.asarray(color, dtype=np.float64) * 255.0).clip(0.0, 255.0).astype(np.uint8)
    return np.tile(rgba, (len(mesh.vertices), 1))


def scene_to_trimesh(
    scene: Scene,
    selection: object = None,
) -> trimesh.Scene:
    """Build a trimesh.Scene with world-transformed, vertex-colored meshes.

    When selection is None, exports scene.visible_objects(); otherwise exports
    the selected objects (in scene order).
    """
    objs = selected_objects(scene, selection) if selection is not None else scene.visible_objects()
    out = trimesh.Scene()
    for obj in objs:
        mesh = obj.world_mesh()
        if len(mesh.vertices) > 0:
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh=mesh, vertex_colors=_vertex_colors(mesh, obj.color)
            )
        mesh.metadata.update({
            "editor_id": obj.id,
            "name": obj.name,
            "kind": obj.kind,
            "holo": bool(obj.holo),
            "color": list(obj.color),
        })
        out.add_geometry(mesh, node_name=obj.id, geom_name=obj.id)
    return out


def export_scene(scene: Scene, path: PathLike, selection: object = None) -> Path:
    """Atomically export a Scene (or selection) to .glb or .obj; return the path."""
    dest = Path(path)
    ext = dest.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported export extension {dest.suffix!r}; expected one of {SUPPORTED_FORMATS}")
    if dest.parent and not dest.parent.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)

    payload = scene_to_trimesh(scene, selection).export(file_type=ext.lstrip("."))
    data = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)

    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent) if str(dest.parent) else ".",
                                    prefix=dest.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def export_glb(scene: Scene, path: PathLike, selection: object = None) -> Path:
    """Export to GLB (appending .glb if path has no extension)."""
    dest = Path(path)
    if dest.suffix.lower() != ".glb":
        dest = dest.with_suffix(".glb")
    return export_scene(scene, dest, selection)


def export_obj(scene: Scene, path: PathLike, selection: object = None) -> Path:
    """Export to OBJ (appending .obj if path has no extension)."""
    dest = Path(path)
    if dest.suffix.lower() != ".obj":
        dest = dest.with_suffix(".obj")
    return export_scene(scene, dest, selection)


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    from .scene import make_primitive

    scene = Scene()
    a = make_primitive("box", size=1.0, color=(1.0, 0.0, 0.0, 1.0), object_id="a")
    b = make_primitive("sphere", size=2.0, color=(0.0, 1.0, 0.0, 0.5), object_id="b")
    c = make_primitive("cone", size=0.5, color=(0.0, 0.0, 1.0, 1.0), object_id="c")
    a.position = np.array([1.0, 0.0, 0.0])
    b.position = np.array([-3.0, 2.0, 1.0])
    b.scale = np.array([1.0, 1.0, 2.0])
    c.visible = False
    scene.add(a)
    scene.add(b)
    scene.add(c)

    ts = scene_to_trimesh(scene)
    check("scene_to_trimesh skips hidden objects", set(ts.geometry.keys()) == {"a", "b"})
    check("world transforms baked into geometry",
          np.allclose(ts.geometry["a"].bounds, a.world_bounds())
          and np.allclose(ts.geometry["b"].bounds, b.world_bounds()))
    expected_c = np.round(np.array(b.color) * 255).astype(np.uint8)
    check("vertex colors applied",
          np.array_equal(ts.geometry["b"].visual.vertex_colors[0], expected_c))

    with tempfile.TemporaryDirectory() as td:
        gpath = Path(td) / "scene.glb"
        opath = Path(td) / "scene.obj"
        check("export_glb", export_glb(scene, gpath) == gpath and gpath.exists())
        check("export_obj", export_obj(scene, opath) == opath and opath.exists())
        leftovers = [p.name for p in Path(td).iterdir() if p.name.endswith(".tmp")]
        check("no .tmp leftovers", not leftovers, str(leftovers))

        loaded = trimesh.load(str(gpath), force="scene")
        check("GLB round-trip geometry names", set(loaded.geometry.keys()) == {"a", "b"})
        check("GLB round-trip bounds",
              np.allclose(loaded.geometry["a"].bounds, a.world_bounds(), atol=1e-5)
              and np.allclose(loaded.geometry["b"].bounds, b.world_bounds(), atol=1e-5))
        check("GLB round-trip vertex colors",
              np.allclose(loaded.geometry["b"].visual.vertex_colors[0, :3], expected_c[:3], atol=1.0))

        # trimesh's OBJ loader merges all `o` blocks into a single geometry,
        # so compare the combined scene bounds and total face count.
        loaded_obj = trimesh.load(str(opath), force="scene")
        merged = loaded_obj.to_geometry()
        expected_bounds = np.stack([
            np.minimum(a.world_bounds()[0], b.world_bounds()[0]),
            np.maximum(a.world_bounds()[1], b.world_bounds()[1]),
        ], axis=0)
        check("OBJ round-trip loads both meshes",
              len(merged.faces) == len(a.mesh.faces) + len(b.mesh.faces))
        check("OBJ round-trip bounds", np.allclose(merged.bounds, expected_bounds, atol=1e-4))

        sel_path = Path(td) / "selected.glb"
        export_scene(scene, sel_path, selection={"b"})
        loaded_sel = trimesh.load(str(sel_path), force="scene")
        check("selection-only export", set(loaded_sel.geometry.keys()) == {"b"})

        # atomic replace of an existing file
        export_scene(scene, gpath, selection={"a"})
        loaded_re = trimesh.load(str(gpath), force="scene")
        check("export overwrites existing file", set(loaded_re.geometry.keys()) == {"a"})

        # unsupported extension
        try:
            export_scene(scene, Path(td) / "scene.stl")
            check("bad extension raises ValueError", False)
        except ValueError:
            check("bad extension raises ValueError", True)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
