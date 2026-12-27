"""Headless 3D scene graph: objects, transforms, primitives, and the Scene container.

Each Object3D keeps a local-space trimesh.Trimesh plus position, XYZ Euler rotation
(in radians), and non-uniform scale. World transforms use T @ Rz @ Ry @ Rx @ S,
matching trimesh.transformations.euler_matrix with its default 'sxyz' axes.

Self-test: python -m mirage.editor.scene
"""
from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
import trimesh.transformations as tf

DEFAULT_COLOR: Tuple[float, float, float, float] = (0.4, 0.9, 1.0, 1.0)
"""Default holographic cyan RGBA (0..1)."""

PRIMITIVE_KINDS: Tuple[str, ...] = (
    "box", "sphere", "cylinder", "cone", "torus", "icosphere", "capsule",
)


def _vec3(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr.copy()


def _color(value: Sequence[float] | np.ndarray, name: str = "color") -> Tuple[float, float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"{name} must have shape (4,) (RGBA), got {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} must be four finite values in 0..1")
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays to plain Python values for to_dict()."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@dataclass
class Object3D:
    """One mesh object in local space with a transform and holographic style flags."""

    id: str
    name: str
    kind: str
    mesh: trimesh.Trimesh
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    color: Tuple[float, float, float, float] = DEFAULT_COLOR
    visible: bool = True
    holo: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, trimesh.Trimesh):
            raise TypeError(f"mesh must be a trimesh.Trimesh, got {type(self.mesh).__name__}")
        self.position = _vec3(self.position, "position")
        self.rotation = _vec3(self.rotation, "rotation")
        self.scale = _vec3(self.scale, "scale")
        self.color = _color(self.color)
        if not isinstance(self.metadata, dict):
            self.metadata = dict(self.metadata)

    # ---------------------------------------------------------------- transforms

    def world_matrix(self) -> np.ndarray:
        """Return the 4x4 homogeneous local-to-world matrix (T @ Rz @ Ry @ Rx @ S)."""
        mat = tf.euler_matrix(float(self.rotation[0]), float(self.rotation[1]), float(self.rotation[2]))
        mat[:3, :3] *= self.scale[np.newaxis, :]
        mat[:3, 3] = self.position
        return mat

    def world_mesh(self) -> trimesh.Trimesh:
        """Return a copy of the mesh with the world transform baked into its vertices."""
        mesh = self.mesh.copy()
        mesh.apply_transform(self.world_matrix())
        return mesh

    def world_bounds(self) -> np.ndarray:
        """Return world-space (2, 3) bounds [min, max]."""
        mesh = self.world_mesh()
        if len(mesh.vertices) == 0:
            return np.tile(self.position, (2, 1))
        return np.asarray(mesh.bounds, dtype=np.float64).copy()

    # --------------------------------------------------------------- serialization

    def copy(self) -> Object3D:
        """Return an independent deep copy (mesh, arrays, and metadata)."""
        return Object3D(
            id=self.id,
            name=self.name,
            kind=self.kind,
            mesh=self.mesh.copy(),
            position=self.position.copy(),
            rotation=self.rotation.copy(),
            scale=self.scale.copy(),
            color=self.color,
            visible=self.visible,
            holo=self.holo,
            metadata=copy.deepcopy(self.metadata),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the object (including mesh geometry) to a plain dict."""
        data: Dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "vertices": self.mesh.vertices.tolist(),
            "faces": self.mesh.faces.tolist(),
            "position": self.position.tolist(),
            "rotation": self.rotation.tolist(),
            "scale": self.scale.tolist(),
            "color": list(self.color),
            "visible": self.visible,
            "holo": self.holo,
            "metadata": _jsonable(self.metadata),
        }
        try:
            vcolors = self.mesh.visual.vertex_colors
        except (AttributeError, ValueError, TypeError):
            vcolors = None
        if vcolors is not None and len(vcolors) == len(self.mesh.vertices):
            data["vertex_colors"] = np.asarray(vcolors, dtype=np.uint8).tolist()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Object3D:
        """Reconstruct an Object3D from to_dict() output."""
        mesh = trimesh.Trimesh(
            vertices=np.asarray(data["vertices"], dtype=np.float64),
            faces=np.asarray(data["faces"], dtype=np.int64),
            process=False,
        )
        if "vertex_colors" in data:
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh=mesh, vertex_colors=np.asarray(data["vertex_colors"], dtype=np.uint8)
            )
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            kind=str(data["kind"]),
            mesh=mesh,
            position=data.get("position", np.zeros(3)),
            rotation=data.get("rotation", np.zeros(3)),
            scale=data.get("scale", np.ones(3)),
            color=data.get("color", DEFAULT_COLOR),
            visible=bool(data.get("visible", True)),
            holo=bool(data.get("holo", True)),
            metadata=dict(data.get("metadata", {})),
        )


class Scene:
    """Ordered collection of Object3D keyed by unique id."""

    def __init__(self, objects: Iterable[Object3D] = ()) -> None:
        self._objects: Dict[str, Object3D] = {}
        self._counters: Dict[str, int] = {}
        for obj in objects:
            self.add(obj)

    # ------------------------------------------------------------------ accessors

    def add(self, obj: Object3D) -> Object3D:
        """Add an object; raise ValueError if its id is already in use."""
        if not isinstance(obj, Object3D):
            raise TypeError(f"expected Object3D, got {type(obj).__name__}")
        if obj.id in self._objects:
            raise ValueError(f"object id {obj.id!r} already exists in scene")
        self._objects[obj.id] = obj
        return obj

    def remove(self, id: str) -> Object3D:
        """Remove and return the object with the given id; raise KeyError if absent."""
        try:
            return self._objects.pop(id)
        except KeyError:
            raise KeyError(f"no object with id {id!r} in scene") from None

    def get(self, id: str) -> Optional[Object3D]:
        """Return the object with the given id, or None if absent."""
        return self._objects.get(id)

    def __contains__(self, id: object) -> bool:
        return id in self._objects

    def objects(self) -> List[Object3D]:
        """Return all objects in insertion order."""
        return list(self._objects.values())

    def visible_objects(self) -> List[Object3D]:
        """Return objects with visible=True in insertion order."""
        return [obj for obj in self._objects.values() if obj.visible]

    def __len__(self) -> int:
        return len(self._objects)

    def __iter__(self) -> Iterator[Object3D]:
        return iter(self._objects.values())

    # ------------------------------------------------------------------ mutations

    def next_id(self, prefix: str = "obj") -> str:
        """Return a fresh unique id of the form '<prefix>_<n>' (monotonic per prefix)."""
        n = self._counters.get(prefix, 0)
        while True:
            n += 1
            candidate = f"{prefix}_{n}"
            if candidate not in self._objects:
                self._counters[prefix] = n
                return candidate

    def duplicate(
        self,
        id: str,
        offset: Sequence[float] = (0.5, 0.0, 0.0),
        name_suffix: str = " Copy",
    ) -> Object3D:
        """Duplicate an object with a new id, offset position, and name suffix."""
        src = self._objects.get(id)
        if src is None:
            raise KeyError(f"no object with id {id!r} in scene")
        dup = src.copy()
        dup.id = self.next_id(src.kind or "obj")
        dup.name = f"{src.name}{name_suffix}"
        dup.position = dup.position + _vec3(offset, "offset")
        return self.add(dup)

    def clear(self) -> None:
        """Remove all objects and reset id counters."""
        self._objects.clear()
        self._counters.clear()


# --------------------------------------------------------------------- primitives

def _build_primitive_mesh(kind: str) -> trimesh.Trimesh:
    if kind == "box":
        return trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    if kind == "sphere":
        return trimesh.creation.uv_sphere(radius=0.5)
    if kind == "cylinder":
        return trimesh.creation.cylinder(radius=0.5, height=1.0)
    if kind == "cone":
        return trimesh.creation.cone(radius=0.5, height=1.0)
    if kind == "torus":
        return trimesh.creation.torus(major_radius=0.35, minor_radius=0.15)
    if kind == "icosphere":
        return trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    if kind == "capsule":
        return trimesh.creation.capsule(height=0.5, radius=0.25)
    raise ValueError(f"unknown primitive kind {kind!r}; expected one of {PRIMITIVE_KINDS}")


_primitive_counter: Dict[str, int] = {}


def make_primitive(
    kind: str,
    size: float = 1.0,
    color: Sequence[float] = DEFAULT_COLOR,
    *,
    object_id: Optional[str] = None,
    name: Optional[str] = None,
) -> Object3D:
    """Create an Object3D for a primitive, centered at the origin with max extent ~size.

    The generated id uses a module-level counter with the 'prim_' prefix so multiple
    primitives can be added to a Scene without colliding with Scene.next_id() ids.
    """
    if kind not in PRIMITIVE_KINDS:
        raise ValueError(f"unknown primitive kind {kind!r}; expected one of {PRIMITIVE_KINDS}")
    size = float(size)
    if not math.isfinite(size) or size <= 0.0:
        raise ValueError(f"size must be finite and > 0, got {size!r}")

    mesh = _build_primitive_mesh(kind)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    center = (bounds[0] + bounds[1]) * 0.5
    mesh.apply_translation(-center)
    extent = float((bounds[1] - bounds[0]).max())
    if extent > 0.0:
        mesh.apply_scale(size / extent)

    n = _primitive_counter.get(kind, 0) + 1
    _primitive_counter[kind] = n
    return Object3D(
        id=object_id if object_id is not None else f"prim_{kind}_{n}",
        name=name if name is not None else kind.capitalize(),
        kind=kind,
        mesh=mesh,
        color=_color(color),
    )


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    # primitives: all kinds centered with extent ~size
    for kind in PRIMITIVE_KINDS:
        obj = make_primitive(kind, size=2.0)
        b = obj.world_bounds()
        center = (b[0] + b[1]) * 0.5
        extent = (b[1] - b[0]).max()
        check(f"primitive {kind}: centered, extent 2.0",
              np.allclose(center, 0.0, atol=1e-6) and np.isclose(extent, 2.0, atol=1e-5),
              f"center={np.round(center, 4)}, extent={extent:.4f}")

    box = make_primitive("box", size=1.0, color=(1.0, 0.2, 0.3, 0.8))
    check("defaults", box.visible and box.holo and box.color == (1.0, 0.2, 0.3, 0.8)
          and box.id.startswith("prim_box_"))

    # world_matrix / world_mesh / world_bounds consistency
    obj = make_primitive("box", size=1.0)
    obj.position = np.array([1.0, 2.0, 3.0])
    obj.rotation = np.array([0.0, 0.0, math.pi / 2])
    obj.scale = np.array([2.0, 1.0, 0.5])
    m = obj.world_matrix()
    check("world_matrix shape and finite", m.shape == (4, 4) and np.all(np.isfinite(m)))
    check("world_matrix translation", np.allclose(m[:3, 3], obj.position))
    check("world_matrix rotation+scale", np.allclose(m[:3, :3], tf.euler_matrix(0, 0, math.pi / 2)[:3, :3] @ np.diag(obj.scale)))
    wm = obj.world_mesh()
    check("world_mesh vertices transformed", np.allclose(wm.vertices, tf.transform_points(obj.mesh.vertices, m)))
    check("world_mesh is a copy", not np.shares_memory(wm.vertices, obj.mesh.vertices))
    check("world_bounds matches world_mesh", np.allclose(obj.world_bounds(), wm.bounds))

    # copy isolation
    c = obj.copy()
    c.mesh.vertices[0] += 10.0
    c.position[0] += 5.0
    c.metadata["tag"] = "x"
    check("copy is deep", not np.allclose(c.position, obj.position)
          and not np.allclose(c.mesh.vertices, obj.mesh.vertices)
          and "tag" not in obj.metadata)

    # to_dict / from_dict round-trip
    obj.metadata = {"author": "mirage", "count": 3, "weights": np.array([1.0, 2.0])}
    d = obj.to_dict()
    restored = Object3D.from_dict(d)
    check("to_dict/from_dict round-trip",
          restored.id == obj.id and restored.name == obj.name and restored.kind == obj.kind
          and np.allclose(restored.position, obj.position)
          and np.allclose(restored.rotation, obj.rotation)
          and np.allclose(restored.scale, obj.scale)
          and restored.color == obj.color and restored.visible == obj.visible
          and restored.holo == obj.holo
          and restored.metadata["count"] == 3
          and np.array_equal(restored.mesh.vertices, obj.mesh.vertices)
          and np.array_equal(restored.mesh.faces, obj.mesh.faces))

    # Scene operations
    scene = Scene()
    a = make_primitive("box", name="First")
    b = make_primitive("sphere", name="Second")
    b.visible = False
    scene.add(a)
    scene.add(b)
    check("len / iter / get", len(scene) == 2 and [o.id for o in scene] == [a.id, b.id] and scene.get(a.id) is a)
    check("visible_objects", [o.id for o in scene.visible_objects()] == [a.id])
    nid1, nid2 = scene.next_id("box"), scene.next_id("box")
    check("next_id monotonic and unique", nid1 != nid2 and nid1 not in (a.id, b.id))
    dup = scene.duplicate(a.id, offset=(1.0, 0.0, 0.0))
    check("duplicate new id, name suffix, offset",
          dup.id != a.id and dup.name == "First Copy"
          and np.allclose(dup.position, a.position + np.array([1.0, 0.0, 0.0]))
          and not np.shares_memory(dup.mesh.vertices, a.mesh.vertices))
    check("duplicate missing raises", _raises(lambda: scene.duplicate("missing")))
    check("add duplicate id raises", _raises(lambda: scene.add(a.copy())))
    removed = scene.remove(a.id)
    check("remove returns object", removed.id == a.id and scene.get(a.id) is None)
    check("remove missing raises", _raises(lambda: scene.remove("missing")))
    scene.clear()
    check("clear", len(scene) == 0 and len(scene.objects()) == 0)

    # validation
    check("bad primitive kind raises", _raises(lambda: make_primitive("donut")))
    check("bad size raises", _raises(lambda: make_primitive("box", size=0.0)))
    check("bad vector raises", _raises(lambda: Object3D("x", "x", "box", trimesh.creation.box(), position=[0.0, float("nan"), 0.0])))
    check("bad color raises", _raises(lambda: make_primitive("box", color=(1.5, 0.0, 0.0, 1.0))))
    return all(results)


def _raises(fn: Any) -> bool:
    try:
        fn()
    except (ValueError, KeyError, TypeError):
        return True
    return False


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
