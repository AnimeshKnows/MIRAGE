"""Mesh generation from 2D air-drawing strokes: extrude and revolve.

Closed strokes are extruded as watertight solids via pure-numpy ear-clipping
triangulation (no shapely / mapbox_earcut required). Open strokes are swept into
tubes using a parallel-transport frame. Revolve turns a 2D profile (radius, height)
into a surface of revolution; closed profiles (or capped open profiles) are watertight.

Self-test:  python -m mirage.draw.geometry
"""
from __future__ import annotations

import math
import sys
from typing import Any, Sequence

import numpy as np
import trimesh

from .stroke import Stroke, _plane_basis

_EPS = 1e-12


# ---- 2D polygon utilities (pure numpy) ------------------------------------
def _scale2d(pts: np.ndarray) -> float:
    if len(pts) == 0:
        return 1.0
    span = pts.max(axis=0) - pts.min(axis=0)
    return max(float(np.linalg.norm(span)), 1e-9)


def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Signed area of parallelogram (b-a) x (c-a)."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _signed_area2(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _segments_intersect(a: np.ndarray, b: np.ndarray,
                        c: np.ndarray, d: np.ndarray, eps: float) -> bool:
    o1, o2 = _cross2(a, b, c), _cross2(a, b, d)
    o3, o4 = _cross2(c, d, a), _cross2(c, d, b)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and \
       ((o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)):
        return True
    if abs(o1) <= eps and min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps \
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps:
        return True
    if abs(o2) <= eps and min(a[0], b[0]) - eps <= d[0] <= max(a[0], b[0]) + eps \
            and min(a[1], b[1]) - eps <= d[1] <= max(a[1], b[1]) + eps:
        return True
    if abs(o3) <= eps and min(c[0], d[0]) - eps <= a[0] <= max(c[0], d[0]) + eps \
            and min(c[1], d[1]) - eps <= a[1] <= max(c[1], d[1]) + eps:
        return True
    if abs(o4) <= eps and min(c[0], d[0]) - eps <= b[0] <= max(c[0], d[0]) + eps \
            and min(c[1], d[1]) - eps <= b[1] <= max(c[1], d[1]) + eps:
        return True
    return False


def _self_intersects(poly: np.ndarray, scale: float) -> bool:
    m = len(poly)
    eps = 1e-10 * scale
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue  # adjacent across the wrap-around
            c, d = poly[j], poly[(j + 1) % m]
            if _segments_intersect(a, b, c, d, eps):
                return True
    return False


def prepare_polygon(points: Any, tol: float = 1e-9) -> np.ndarray:
    """Clean a simple 2D polygon into CCW order: drop duplicates/collinear points and validate."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.all(np.isfinite(pts)):
        raise ValueError(f"polygon must be a finite (M, 2) array with M >= 3, got {pts.shape}")
    scale = _scale2d(pts)
    dup_tol = tol * scale
    col_tol = 1e-10 * scale * scale

    cleaned: list[np.ndarray] = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - cleaned[-1])) > dup_tol:
            cleaned.append(p)
    while len(cleaned) > 1 and float(np.linalg.norm(cleaned[-1] - cleaned[0])) <= dup_tol:
        cleaned.pop()
    if len(cleaned) < 3:
        raise ValueError("degenerate polygon: fewer than 3 distinct vertices")

    changed = True
    while changed and len(cleaned) > 3:
        changed = False
        out: list[np.ndarray] = []
        m = len(cleaned)
        for i in range(m):
            a, b, c = cleaned[(i - 1) % m], cleaned[i], cleaned[(i + 1) % m]
            ab, bc = b - a, c - b
            cr = float(ab[0] * bc[1] - ab[1] * bc[0])
            if abs(cr) <= col_tol:
                if float(np.dot(ab, bc)) < -col_tol:
                    raise ValueError("degenerate polygon: spikes are not allowed")
                changed = True
                continue
            out.append(b)
        cleaned = out
    if len(cleaned) < 3:
        raise ValueError("degenerate polygon: fewer than 3 non-collinear vertices")

    poly = np.asarray(cleaned, dtype=np.float64)
    area2 = _signed_area2(poly)
    if abs(area2) <= col_tol:
        raise ValueError("degenerate polygon: zero area")
    if area2 < 0.0:
        poly = poly[::-1].copy()
    if _self_intersects(poly, scale):
        raise ValueError("self-intersecting polygon cannot be extruded")
    return poly


def _ear_clip(poly: np.ndarray) -> np.ndarray:
    """Triangulate an already-prepared CCW simple polygon. Returns (F, 3) CCW face indices."""
    m = len(poly)
    scale = _scale2d(poly)
    area_tol = 1e-11 * scale * scale
    remaining = list(range(m))
    tris: list[tuple[int, int, int]] = []

    while len(remaining) > 3:
        idx = np.asarray(remaining, dtype=np.int64)
        prev = np.roll(idx, 1)
        nxt = np.roll(idx, -1)
        a, b, c = poly[prev], poly[idx], poly[nxt]
        cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])
        order = np.argsort(-cross)
        ear: tuple[int, int, int, int] | None = None
        for pos in order:
            if cross[pos] <= area_tol:
                break
            k, pi, ni = int(idx[pos]), int(prev[pos]), int(nxt[pos])
            others = idx[(idx != pi) & (idx != k) & (idx != ni)]
            if len(others) == 0:
                continue
            p = poly[others]
            d1 = (b[pos, 0] - a[pos, 0]) * (p[:, 1] - a[pos, 1]) - (b[pos, 1] - a[pos, 1]) * (p[:, 0] - a[pos, 0])
            d2 = (c[pos, 0] - b[pos, 0]) * (p[:, 1] - b[pos, 1]) - (c[pos, 1] - b[pos, 1]) * (p[:, 0] - b[pos, 0])
            d3 = (a[pos, 0] - c[pos, 0]) * (p[:, 1] - c[pos, 1]) - (a[pos, 1] - c[pos, 1]) * (p[:, 0] - c[pos, 0])
            inside = (d1 >= -area_tol) & (d2 >= -area_tol) & (d3 >= -area_tol)
            if not np.any(inside):
                ear = (int(pos), pi, k, ni)
                break
        if ear is None:
            raise ValueError("triangulation failed: no convex ear found")
        pos, pi, k, ni = ear
        tris.append((pi, k, ni))
        remaining.pop(pos)

    i0, i1, i2 = remaining
    if _cross2(poly[i0], poly[i1], poly[i2]) <= area_tol:
        raise ValueError("degenerate polygon: final triangle has zero area")
    tris.append((i0, i1, i2))

    tri_area = 0.5 * sum(_cross2(poly[a], poly[b], poly[c]) for a, b, c in tris)
    poly_area = 0.5 * _signed_area2(poly)
    if abs(tri_area - poly_area) > 1e-5 * max(poly_area, 1e-12):
        raise ValueError("triangulation failed: area mismatch")
    return np.asarray(tris, dtype=np.int64)


def triangulate_polygon(points: Any) -> np.ndarray:
    """Pure-numpy ear clipping; returns (F, 3) CCW indices for ``prepare_polygon(points)``."""
    return _ear_clip(prepare_polygon(points))


# ---- 3D frame helpers -----------------------------------------------------
def _plane_frame(stroke: Stroke) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u, v = _plane_basis(stroke.plane_normal)
    return (u.astype(np.float64), v.astype(np.float64),
            stroke.plane_origin.astype(np.float64), stroke.plane_normal.astype(np.float64))


def _world2d(pts2d: np.ndarray, u: np.ndarray, v: np.ndarray,
             origin: np.ndarray) -> np.ndarray:
    return origin[None, :] + pts2d[:, 0:1] * u[None, :] + pts2d[:, 1:2] * v[None, :]


def _clean_polyline(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        raise ValueError("polyline must be a finite (N, 2) array")
    if len(pts) == 0:
        return pts
    limit = tol * max(_scale2d(pts), 1.0)
    out = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - out[-1])) > limit:
            out.append(p)
    return np.asarray(out, dtype=np.float64)


def _parallel_transport_frames(tangents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bishop / parallel-transport (normal, binormal) frames along unit tangents (N, 3)."""
    n = len(tangents)
    normals = np.zeros((n, 3), dtype=np.float64)
    binormals = np.zeros((n, 3), dtype=np.float64)
    t0 = tangents[0]
    ref = np.eye(3)[int(np.argmin(np.abs(t0)))]
    n0 = np.cross(t0, ref)
    n0 /= float(np.linalg.norm(n0))
    normals[0] = n0
    binormals[0] = np.cross(t0, n0)

    for i in range(1, n):
        tp, t = tangents[i - 1], tangents[i]
        axis = np.cross(tp, t)
        s = float(np.linalg.norm(axis))
        c = float(np.clip(np.dot(tp, t), -1.0, 1.0))
        prev = normals[i - 1]
        if s < 1e-10:
            ni = prev - t * float(np.dot(prev, t))
        elif c < -0.99999:
            fallback = np.eye(3)[int(np.argmin(np.abs(t)))]
            ni = np.cross(t, fallback)
        else:
            k = axis / s
            angle = math.atan2(s, c)
            ca, sa = math.cos(angle), math.sin(angle)
            ni = prev * ca + np.cross(k, prev) * sa + k * float(np.dot(k, prev)) * (1.0 - ca)
            ni -= t * float(np.dot(ni, t))
        norm = float(np.linalg.norm(ni))
        if norm < 1e-10:
            fallback = np.eye(3)[int(np.argmin(np.abs(t)))]
            ni = np.cross(t, fallback)
        ni /= float(np.linalg.norm(ni))
        normals[i] = ni
        binormals[i] = np.cross(t, ni)
    return normals, binormals


def _validate_positive(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _validate_segments(segments: int) -> int:
    if isinstance(segments, bool) or not isinstance(segments, (int, np.integer)):
        raise ValueError(f"segments must be an integer >= 3, got {segments!r}")
    val = int(segments)
    if val < 3:
        raise ValueError(f"segments must be >= 3, got {val}")
    return val


def _mesh(vertices: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=np.asarray(vertices, dtype=np.float64),
                           faces=np.asarray(faces, dtype=np.int64), process=False)


# ---- extrude --------------------------------------------------------------
def extrude_stroke(
    stroke: Stroke,
    depth: float = 0.2,
    width: float = 0.04,
    segments: int = 12,
    radius: float | None = None,
    stroke_width: float | None = None,
) -> trimesh.Trimesh:
    """Turn a stroke into a 3D mesh.

    * Closed stroke: ear-clipped top/bottom caps plus side walls, centered on the
      drawing plane and extruded ``depth`` along ``plane_normal`` (watertight solid).
    * Open stroke: a closed circular tube swept along the polyline with parallel
      transport frames; tube radius is ``radius`` if given, else half of ``width``.
    """
    depth = _validate_positive(depth, "depth")
    segments = _validate_segments(segments)
    if stroke_width is not None:
        width = _validate_positive(stroke_width, "stroke_width")
    else:
        width = _validate_positive(width, "width")
    rad = _validate_positive(radius, "radius") if radius is not None else width / 2.0

    u, v, origin, normal = _plane_frame(stroke)

    if stroke.is_closed:
        poly = prepare_polygon(stroke.points)
        faces2d = _ear_clip(poly)
        m = len(poly)
        mid = _world2d(poly, u, v, origin)
        bottom = mid - 0.5 * depth * normal[None, :]
        top = mid + 0.5 * depth * normal[None, :]
        vertices = np.vstack([bottom, top])
        faces: list[list[int]] = []
        for a, b, c in faces2d:
            faces.append([m + int(a), m + int(b), m + int(c)])  # top cap (+normal)
            faces.append([int(a), int(c), int(b)])              # bottom cap (-normal)
        for i in range(m):
            j = (i + 1) % m
            faces.append([i, j, m + j])
            faces.append([i, m + j, m + i])
        return _mesh(vertices, faces)

    path = _clean_polyline(stroke.points)
    if len(path) < 2:
        raise ValueError("open stroke needs at least 2 distinct points to extrude")
    center = _world2d(path, u, v, origin)
    diffs = np.diff(center, axis=0)
    tangents = np.zeros_like(center)
    tangents[0] = diffs[0]
    tangents[-1] = diffs[-1]
    tangents[1:-1] = diffs[:-1] + diffs[1:]
    norms = np.linalg.norm(tangents, axis=1)
    if np.any(norms <= _EPS):
        raise ValueError("degenerate polyline tangents")
    tangents /= norms[:, None]
    normals_f, binormals_f = _parallel_transport_frames(tangents)

    theta = 2.0 * math.pi * np.arange(segments, dtype=np.float64) / segments
    cs, sn = np.cos(theta), np.sin(theta)
    rings = (center[:, None, :]
             + rad * (cs[None, :, None] * normals_f[:, None, :]
                      + sn[None, :, None] * binormals_f[:, None, :]))
    vertices = rings.reshape(-1, 3)
    c0 = len(vertices)
    c1 = c0 + 1
    vertices = np.vstack([vertices, center[0], center[-1]])

    faces = []
    for i in range(len(center) - 1):
        r0, r1 = i * segments, (i + 1) * segments
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([r0 + k, r0 + kn, r1 + kn])
            faces.append([r0 + k, r1 + kn, r1 + k])
    last = (len(center) - 1) * segments
    for k in range(segments):
        kn = (k + 1) % segments
        faces.append([c0, kn, k])                 # start cap faces -tangent
        faces.append([c1, last + k, last + kn])   # end cap faces +tangent
    return _mesh(vertices, faces)


# ---- revolve --------------------------------------------------------------
def _revolve_basis(axis: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (U, V, A) with cross(U, V) == -A, so CCW (radius, height) faces point outward."""
    if axis == "y":
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    if axis == "x":
        return np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")


def revolve_stroke(
    stroke: Stroke,
    segments: int = 32,
    axis: str = "y",
    cap_ends: bool = True,
) -> trimesh.Trimesh:
    """Revolve a 2D profile around a world axis into a mesh.

    For ``axis='y'`` the profile is ``(x=radius, y=height)`` revolved about the y-axis;
    for ``axis='x'`` it is ``(x=height, y=radius)`` revolved about the x-axis.
    Negative radii are clamped to 0, and points on the axis become single shared
    pole vertices. Closed profiles produce watertight solids; open profiles are
    capped to the axis by default (``cap_ends=True``) so they are watertight too.
    """
    segments = _validate_segments(segments)
    U, V, A = _revolve_basis(axis)
    raw = np.asarray(stroke.points, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2 or len(raw) < 2 or not np.all(np.isfinite(raw)):
        raise ValueError(f"profile must be a finite (N, 2) array with N >= 2, got {raw.shape}")

    if axis == "y":
        radius, height = np.maximum(raw[:, 0], 0.0), raw[:, 1]
    else:
        radius, height = np.maximum(raw[:, 1], 0.0), raw[:, 0]
    profile = np.column_stack([radius, height])
    profile = _clean_polyline(profile)
    if len(profile) < 2:
        raise ValueError("degenerate revolve profile")
    scale = max(_scale2d(profile), 1.0)
    pole_tol = max(1e-9, 1e-8 * scale)
    if float(np.max(profile[:, 0])) <= pole_tol:
        raise ValueError("revolve profile has no positive radius")

    closed = stroke.is_closed
    if closed and len(profile) >= 3:
        profile = prepare_polygon(profile)
    elif closed:
        raise ValueError("closed revolve profile needs at least 3 distinct points")
    else:
        # Orient open profiles so the filled region (profile + axis return) is CCW;
        # this puts the lower end at profile[0] and makes cap normals point outward.
        contour = np.vstack([profile, [[0.0, profile[-1, 1]], [0.0, profile[0, 1]]]])
        if _signed_area2(contour) < 0.0:
            profile = profile[::-1].copy()

    theta = 2.0 * math.pi * np.arange(segments, dtype=np.float64) / segments
    radial = (np.cos(theta)[None, :, None] * U[None, None, :]
              + np.sin(theta)[None, :, None] * V[None, None, :])

    verts: list[np.ndarray] = []
    rings: list[list[int]] = []
    for r, h in profile:
        if r <= pole_tol:
            idx = len(verts)
            verts.append(A * h)
            rings.append([idx])
        else:
            start = len(verts)
            verts.extend((A * h + r * radial[0]).tolist())
            rings.append(list(range(start, start + segments)))

    faces: list[list[int]] = []
    edge_count = len(profile) if closed else len(profile) - 1
    for i in range(edge_count):
        j = (i + 1) % len(profile)
        ri, rj = rings[i], rings[j]
        if len(ri) == 1 and len(rj) == 1:
            continue  # edge lies on the axis: zero-area surface
        if len(ri) == 1:
            pole = ri[0]
            for k in range(segments):
                kn = (k + 1) % segments
                faces.append([pole, rj[k], rj[kn]])
        elif len(rj) == 1:
            pole = rj[0]
            for k in range(segments):
                kn = (k + 1) % segments
                faces.append([ri[k], pole, ri[kn]])
        else:
            for k in range(segments):
                kn = (k + 1) % segments
                faces.append([ri[k], rj[k], rj[kn]])
                faces.append([ri[k], rj[kn], ri[kn]])

    if not closed and cap_ends:
        if len(rings[0]) > 1:
            c0 = len(verts)
            verts.append(A * profile[0, 1])
            r0 = rings[0]
            for k in range(segments):
                kn = (k + 1) % segments
                faces.append([c0, r0[k], r0[kn]])
        if len(rings[-1]) > 1:
            c1 = len(verts)
            verts.append(A * profile[-1, 1])
            r1 = rings[-1]
            for k in range(segments):
                kn = (k + 1) % segments
                faces.append([c1, r1[kn], r1[k]])

    if not faces:
        raise ValueError("revolve produced no geometry")
    return _mesh(np.asarray(verts, dtype=np.float64), faces)


def stroke_to_mesh(stroke: Stroke, mode: str = "extrude", **kwargs: Any) -> trimesh.Trimesh:
    """Dispatch ``stroke`` to ``extrude_stroke`` or ``revolve_stroke``."""
    if mode == "extrude":
        return extrude_stroke(stroke, **kwargs)
    if mode == "revolve":
        return revolve_stroke(stroke, **kwargs)
    raise ValueError(f"mode must be 'extrude' or 'revolve', got {mode!r}")


# ---- self-test ------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: list[bool] = []

    def check(name: str, ok: bool) -> None:
        results.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    def raises_value_error(fn: Any) -> bool:
        try:
            fn()
        except ValueError:
            return True
        return False

    def valid(mesh: trimesh.Trimesh) -> bool:
        return (len(mesh.vertices) > 0 and len(mesh.faces) > 0
                and np.all(np.isfinite(mesh.vertices))
                and np.all(np.isfinite(mesh.faces)))

    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    s = Stroke(square, closed=True)
    m = extrude_stroke(s, depth=0.2)
    check("closed square extrude watertight & volume",
          valid(m) and m.is_watertight and m.is_winding_consistent
          and abs(m.volume - 0.2) < 1e-5 and len(m.vertices) == 8 and len(m.faces) == 12)

    cw = Stroke(square[::-1].copy(), closed=True)
    mcw = extrude_stroke(cw, depth=0.2)
    check("CW winding normalized", mcw.is_watertight and mcw.is_winding_consistent
          and abs(mcw.volume - 0.2) < 1e-5)

    with_collinear = np.array([[0, 0], [0.5, 0], [1, 0], [1, 0.5], [1, 1],
                               [0.5, 1], [0, 1], [0, 0.5]], dtype=np.float32)
    mcol = extrude_stroke(Stroke(with_collinear, closed=True), depth=0.2)
    check("collinear vertices cleaned", mcol.is_watertight and abs(mcol.volume - 0.2) < 1e-5)

    lshape = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=np.float32)
    ml = extrude_stroke(Stroke(lshape, closed=True), depth=0.5)
    check("concave polygon ear clipping", ml.is_watertight and ml.is_winding_consistent
          and abs(ml.volume - 1.5) < 1e-5)

    tri_faces = triangulate_polygon(lshape)
    check("triangulate_polygon face count", len(tri_faces) == len(lshape) - 2)

    open_line = Stroke(np.array([[0, 0], [0.5, 0.2], [1.0, 0.0]], dtype=np.float32))
    tube = extrude_stroke(open_line, width=0.04, segments=10)
    expected_vol = open_line.length * math.pi * 0.02 ** 2
    check("open stroke tube watertight",
          valid(tube) and tube.is_watertight and tube.is_winding_consistent and tube.volume > 0
          and len(tube.vertices) == 3 * 10 + 2)
    poly_area = 0.5 * 10 * math.sin(2.0 * math.pi / 10) * 0.02 ** 2
    check("tube volume matches swept cross-section",
          abs(tube.volume - open_line.length * poly_area) < 0.05 * expected_vol
          and abs(extrude_stroke(open_line, width=0.08, segments=10).volume - 4.0 * tube.volume)
          < 1e-6 * tube.volume)

    # Revolve: annulus with rectangular profile r in [1, 2], h in [0, 1].
    rect = Stroke(np.array([[1, 0], [2, 0], [2, 1], [1, 1]], dtype=np.float32), closed=True)
    rev = revolve_stroke(rect, segments=32, axis="y")
    check("revolve y annulus watertight & volume",
          valid(rev) and rev.is_watertight and rev.is_winding_consistent
          and abs(rev.volume - 3.0 * math.pi) < 0.01 * 3.0 * math.pi)

    profile_x = Stroke(np.array([[0, 1], [0, 2], [1, 2], [1, 1]], dtype=np.float32), closed=True)
    rev_x = revolve_stroke(profile_x, segments=32, axis="x")
    check("revolve x watertight & volume",
          valid(rev_x) and rev_x.is_watertight and rev_x.is_winding_consistent
          and abs(rev_x.volume - 3.0 * math.pi) < 0.01 * 3.0 * math.pi)

    cone = Stroke(np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32), closed=True)
    rev_cone = revolve_stroke(cone, segments=32, axis="y")
    check("revolve pole handling (cone)",
          valid(rev_cone) and rev_cone.is_watertight and rev_cone.is_winding_consistent
          and abs(rev_cone.volume - math.pi / 3.0) < 0.05)

    open_prof = Stroke(np.array([[0, 0], [1, 0], [1, 1]], dtype=np.float32), closed=False)
    rev_open = revolve_stroke(open_prof, segments=24, axis="y")
    check("revolve open profile capped & watertight",
          valid(rev_open) and rev_open.is_watertight and rev_open.is_winding_consistent
          and abs(rev_open.volume - math.pi) < 0.05)
    rev_flipped = revolve_stroke(
        Stroke(open_prof.points[::-1].copy()), segments=24, axis="y")
    check("revolve open profile orientation invariant",
          rev_flipped.is_watertight and rev_flipped.is_winding_consistent
          and abs(rev_flipped.volume - rev_open.volume) < 1e-6)
    rev_x_open = revolve_stroke(
        Stroke(np.array([[1, 0], [1, 1], [0, 1]], dtype=np.float32)), segments=24, axis="x")
    check("revolve open profile on x-axis",
          rev_x_open.is_watertight and rev_x_open.is_winding_consistent
          and abs(rev_x_open.volume - math.pi) < 0.05)

    negative_r = Stroke(np.array([[-0.5, 0], [1, 0], [1, 1], [-0.5, 1]], dtype=np.float32), closed=True)
    rev_neg = revolve_stroke(negative_r, segments=24, axis="y")
    check("negative radius clamped & axis dedup",
          valid(rev_neg) and rev_neg.is_watertight and rev_neg.is_winding_consistent)

    bowtie = Stroke(np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=np.float32), closed=True)
    check("invalid polygons raise ValueError",
          raises_value_error(lambda: extrude_stroke(bowtie))
          and raises_value_error(lambda: extrude_stroke(Stroke(np.zeros((3, 2)), closed=True)))
          and raises_value_error(lambda: extrude_stroke(Stroke(np.zeros((0, 2)))))
          and raises_value_error(lambda: extrude_stroke(s, depth=0))
          and raises_value_error(lambda: revolve_stroke(rect, axis="z"))
          and raises_value_error(lambda: revolve_stroke(rect, segments=2)))

    check("stroke_to_mesh dispatch",
          stroke_to_mesh(s, mode="extrude", depth=0.3).is_watertight
          and stroke_to_mesh(rect, mode="revolve", segments=16).is_watertight
          and raises_value_error(lambda: stroke_to_mesh(s, mode="unknown")))

    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
