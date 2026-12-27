"""Model loading and normalization for MIRAGE library entries.

Supports loading local ``.glb``/``.obj`` files via trimesh and building procedural
primitives for entries that have a ``generator`` but no file path.

Self-test:  python -m mirage.library.loader
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import trimesh
from trimesh import creation

from .index import ModelEntry

SUPPORTED_EXTENSIONS = {".glb", ".obj"}


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be loaded or generated."""


def _as_trimesh(obj: object, *, source: str) -> trimesh.Trimesh:
    """Coerce trimesh load results to a single Trimesh."""
    if isinstance(obj, trimesh.Trimesh):
        mesh = obj
    elif isinstance(obj, trimesh.Scene):
        # to_geometry() (or dump(concatenate=True) on older trimesh) applies
        # scene-graph transforms and merges all meshes.
        try:
            dumped = obj.to_geometry() if hasattr(obj, "to_geometry") else obj.dump(concatenate=True)
        except Exception as exc:
            raise ModelLoadError(f"failed to dump scene {source}: {exc}") from exc
        if isinstance(dumped, trimesh.Trimesh):
            mesh = dumped
        else:
            geometries = [g.copy() for g in obj.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geometries:
                raise ModelLoadError(f"scene contains no mesh geometry: {source}")
            mesh = geometries[0] if len(geometries) == 1 else trimesh.util.concatenate(geometries)
    elif isinstance(obj, (list, tuple)):
        meshes = [m for m in obj if isinstance(m, trimesh.Trimesh)]
        if not meshes:
            raise ModelLoadError(f"no mesh geometry found: {source}")
        mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    else:
        # Some loaders may return PointCloud or other geometry.
        if hasattr(obj, "dump"):
            try:
                dumped = obj.dump(concatenate=True)
            except Exception as exc:
                raise ModelLoadError(f"unsupported geometry type {type(obj).__name__}: {source}") from exc
            return _as_trimesh(dumped, source=source)
        raise ModelLoadError(f"unsupported geometry type {type(obj).__name__}: {source}")

    if not isinstance(mesh, trimesh.Trimesh):
        raise ModelLoadError(f"failed to coerce geometry to Trimesh: {source}")
    if mesh.vertices is None or len(mesh.vertices) == 0:
        raise ModelLoadError(f"mesh has no vertices: {source}")
    if mesh.faces is None or len(mesh.faces) == 0:
        raise ModelLoadError(f"mesh has no faces: {source}")
    # Remove invalid/degenerate data where possible; keep deterministic behavior.
    mesh = mesh.copy()
    if hasattr(mesh, "remove_unreferenced_vertices"):
        mesh.remove_unreferenced_vertices()
    return mesh


def normalize_mesh(mesh: trimesh.Trimesh, target_size: float = 1.0, center: bool = True) -> trimesh.Trimesh:
    """Return a normalized copy of a mesh.

    - scales the largest bounding-box extent to ``target_size``
    - optionally centers the mesh at the origin
    """
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("mesh must be a trimesh.Trimesh")
    target = float(target_size)
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target_size must be a positive finite number")

    out = mesh.copy()
    bounds = np.asarray(out.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
        raise ModelLoadError("mesh bounds are invalid")

    extents = bounds[1] - bounds[0]
    max_extent = float(np.max(extents))
    if not np.isfinite(max_extent) or max_extent <= 0:
        raise ModelLoadError("mesh has zero extent")

    scale = target / max_extent
    out.apply_scale(scale)

    if center:
        # Recompute bounds after scaling.
        b = np.asarray(out.bounds, dtype=np.float64)
        centroid = (b[0] + b[1]) / 2.0
        out.apply_translation(-centroid)

    # Ensure float32 arrays for downstream consumers.
    out.vertices = np.asarray(out.vertices, dtype=np.float32)
    return out


def _generate_primitive(name: str) -> trimesh.Trimesh:
    kind = name.strip().lower()
    if kind == "box":
        return creation.box(extents=(1.0, 1.0, 1.0))
    if kind == "sphere":
        # uv_sphere is available across trimesh versions; normalize handles radius.
        return creation.uv_sphere(radius=0.5, count=[24, 16])
    if kind == "cylinder":
        return creation.cylinder(radius=0.5, height=1.0, sections=32)
    if kind == "cone":
        return creation.cone(radius=0.5, height=1.0, sections=32)
    if kind == "torus":
        return creation.torus(major_radius=0.5, minor_radius=0.2, major_sections=48, minor_sections=24)
    if kind == "icosphere":
        return creation.icosphere(subdivisions=3, radius=0.5)
    if kind == "capsule":
        return creation.capsule(height=1.0, radius=0.25, count=[16, 16])
    raise ModelLoadError(f"unsupported procedural generator: {name!r}")


def load_model(path: str | Path, target_size: float = 1.0) -> trimesh.Trimesh:
    """Load a .glb/.obj model file and return a normalized trimesh.Trimesh."""
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ModelLoadError(f"unsupported model extension: {p.suffix!r}")
    if not p.exists():
        raise ModelLoadError(f"model file not found: {p}")
    try:
        loaded = trimesh.load(p, force=None)
    except Exception as exc:
        raise ModelLoadError(f"failed to load model {p}: {exc}") from exc
    mesh = _as_trimesh(loaded, source=str(p))
    return normalize_mesh(mesh, target_size=target_size, center=True)


def load_entry(
    entry: ModelEntry,
    target_size: float = 1.0,
    root: Optional[Union[str, Path]] = None,
) -> trimesh.Trimesh:
    """Load a ModelEntry from a local file or procedural generator."""
    if not isinstance(entry, ModelEntry):
        raise TypeError("entry must be a ModelEntry")

    if entry.path:
        p = Path(entry.path)
        if not p.is_absolute():
            if root is None:
                raise ModelLoadError("relative entry.path requires root")
            p = Path(root) / p
        return load_model(p, target_size=target_size)

    if entry.generator:
        mesh = _generate_primitive(entry.generator)
        mesh = _as_trimesh(mesh, source=f"generator:{entry.generator}")
        return normalize_mesh(mesh, target_size=target_size, center=True)

    raise ModelLoadError(f"entry {entry.id!r} has neither path nor generator")


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    import tempfile

    from .index import ModelEntry

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    # Procedural primitives
    kinds = ["box", "sphere", "cylinder", "cone", "torus", "icosphere", "capsule"]
    for kind in kinds:
        try:
            mesh = load_entry(ModelEntry(id=kind, name=kind, generator=kind), target_size=2.0)
            extents = mesh.bounds[1] - mesh.bounds[0]
            centered = np.allclose((mesh.bounds[0] + mesh.bounds[1]) / 2.0, 0.0, atol=1e-4)
            ok = (
                isinstance(mesh, trimesh.Trimesh)
                and len(mesh.vertices) > 0
                and len(mesh.faces) > 0
                and np.isclose(float(np.max(extents)), 2.0, atol=1e-3)
                and centered
            )
            check(f"generator {kind}", ok, f"(verts={len(mesh.vertices)} faces={len(mesh.faces)} max_extent={float(np.max(extents)):.3f})")
        except Exception as exc:
            check(f"generator {kind}", False, str(exc))

    # Unknown generator
    try:
        load_entry(ModelEntry(id="x", name="x", generator="pyramid"))
        check("unknown generator rejected", False)
    except ModelLoadError:
        check("unknown generator rejected", True)

    # Missing source
    try:
        load_entry(ModelEntry(id="x", name="x"))
        check("missing path/generator rejected", False)
    except ModelLoadError:
        check("missing path/generator rejected", True)

    # File load round trip
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src = creation.box(extents=(2.0, 1.0, 0.5))
        obj = root / "model.obj"
        glb = root / "model.glb"
        src.export(obj)
        src.export(glb)

        m_obj = load_model(obj, target_size=1.0)
        m_glb = load_model(glb, target_size=1.0)
        for label, m in [("obj", m_obj), ("glb", m_glb)]:
            ext = m.bounds[1] - m.bounds[0]
            check(f"load {label}", np.isclose(float(np.max(ext)), 1.0, atol=1e-3) and len(m.faces) > 0)

        entry = ModelEntry(id="file", name="File", path="model.obj")
        try:
            load_entry(entry, root=root)
            check("relative path needs root resolved", True)
        except Exception as exc:
            check("relative path needs root resolved", False, str(exc))

        try:
            load_entry(ModelEntry(id="bad", name="Bad", path="model.stl"), root=root)
            check("unsupported extension rejected", False)
        except ModelLoadError:
            check("unsupported extension rejected", True)

        try:
            load_entry(ModelEntry(id="missing", name="Missing", path="nope.obj"), root=root)
            check("missing file rejected", False)
        except ModelLoadError:
            check("missing file rejected", True)

    # normalize_mesh validation
    try:
        normalize_mesh("not-a-mesh")  # type: ignore[arg-type]
        check("normalize_mesh type check", False)
    except TypeError:
        check("normalize_mesh type check", True)

    try:
        normalize_mesh(creation.box(extents=(1, 1, 1)), target_size=0.0)
        check("normalize_mesh rejects bad target", False)
    except ValueError:
        check("normalize_mesh rejects bad target", True)

    # Scene coercion
    scene = trimesh.Scene()
    scene.add_geometry(creation.box(extents=(1, 2, 3)), node_name="a")
    scene.add_geometry(creation.cylinder(radius=0.2, height=1.0), node_name="b")
    mesh = _as_trimesh(scene, source="scene")
    check("scene coerces to single mesh", isinstance(mesh, trimesh.Trimesh) and len(mesh.faces) > 0)

    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
