"""2D air-drawing stroke representation and capture on a drawing plane.

A stroke lives in a local 2D coordinate frame attached to a plane in world space
(``plane_origin``, ``plane_normal``). ``to_3d`` maps those coordinates into world
3D with a right-handed orthonormal basis derived from ``plane_normal``.

Self-test:  python -m mirage.draw.stroke
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

_EPS = 1e-8


def _validate_points2d(points: Any) -> np.ndarray:
    """Return a finite (N, 2) float32 copy; accept an empty sequence as (0, 2)."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("points must be finite")
    return arr.copy()


def _validate_vec3(vec: Any, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr.copy()


def _validate_nonneg(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal (u, v) spanning the plane so that cross(u, v) == normal."""
    n = np.asarray(normal, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if n_norm < _EPS:
        raise ValueError("plane_normal must be non-zero")
    n = n / n_norm
    ref = np.array([0.0, 1.0, 0.0]) if abs(float(n[1])) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, n)
    u /= float(np.linalg.norm(u))
    v = np.cross(n, u)
    return u.astype(np.float32), v.astype(np.float32)


@dataclass
class Stroke:
    """A 2D polyline in a plane embedded in 3D world space.

    ``closed=True`` means the last point connects back to the first; a duplicated
    trailing point equal to the first is allowed but not required.
    """

    points: np.ndarray
    closed: bool = False
    plane_origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    plane_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float32))
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = _validate_points2d(self.points)
        self.closed = bool(self.closed)
        self.plane_origin = _validate_vec3(self.plane_origin, "plane_origin")
        normal = _validate_vec3(self.plane_normal, "plane_normal")
        norm = float(np.linalg.norm(normal))
        if norm < _EPS:
            raise ValueError("plane_normal must be non-zero")
        self.plane_normal = (normal / norm).astype(np.float32)
        if self.metadata is None:
            self.metadata = {}
        elif not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dict")

    # ---- properties -------------------------------------------------------
    @property
    def n_points(self) -> int:
        return int(len(self.points))

    @property
    def is_empty(self) -> bool:
        return self.n_points == 0

    @property
    def is_closed(self) -> bool:
        """True when flagged closed and there are enough points for a polygon."""
        return self.closed and self.n_points >= 3

    @property
    def bbox(self) -> np.ndarray:
        """(xmin, ymin, xmax, ymax) float32; zeros for an empty stroke."""
        if self.is_empty:
            return np.zeros(4, dtype=np.float32)
        p = self.points
        return np.array(
            [float(p[:, 0].min()), float(p[:, 1].min()),
             float(p[:, 0].max()), float(p[:, 1].max())],
            dtype=np.float32,
        )

    @property
    def length(self) -> float:
        """Polyline arclength, including the closing edge for closed loops."""
        p = self.points.astype(np.float64)
        if len(p) < 2:
            return 0.0
        total = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        if self.is_closed:
            closing = float(np.linalg.norm(p[-1] - p[0]))
            if closing > 1e-7:
                total += closing
        return total

    @property
    def centroid(self) -> np.ndarray:
        """(2,) float32 centroid: area centroid for closed polygons, vertex mean otherwise."""
        if self.is_empty:
            return np.zeros(2, dtype=np.float32)
        p = self.points.astype(np.float64)
        if self.is_closed:
            x, y = p[:, 0], p[:, 1]
            twice_area = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            if abs(twice_area) > 1e-10:
                cx = float(np.dot(x + np.roll(x, -1), x * np.roll(y, -1) - np.roll(x, -1) * y))
                cy = float(np.dot(y + np.roll(y, -1), x * np.roll(y, -1) - np.roll(x, -1) * y))
                return np.array([cx / (3.0 * twice_area), cy / (3.0 * twice_area)], dtype=np.float32)
        return p.mean(axis=0).astype(np.float32)

    # ---- operations -------------------------------------------------------
    def close(self, tol: float = 1e-3) -> Stroke:
        """Mark the stroke closed, dropping a duplicated endpoint within ``tol``. Mutates and returns self."""
        tol = _validate_nonneg(tol, "tol")
        if self.n_points >= 2:
            gap = float(np.linalg.norm(self.points[-1].astype(np.float64)
                                       - self.points[0].astype(np.float64)))
            if gap <= tol:
                self.points = self.points[:-1].copy()
        self.closed = True
        return self

    def resample(self, step: float) -> Stroke:
        """Return a new stroke with points spaced by at most ``step`` along arclength."""
        step = float(step)
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError(f"step must be finite and > 0, got {step!r}")
        if self.n_points < 2:
            return replace(self, points=self.points.copy(), metadata=dict(self.metadata))

        p = self.points.astype(np.float64)
        if self.is_closed:
            path = np.vstack([p, p[:1]])
            total = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            if total <= 1e-12:
                return replace(self, points=self.points.copy(), metadata=dict(self.metadata))
            n = max(3, int(round(total / step)))
            dists = np.linspace(0.0, total, n, endpoint=False)
            closed = True
        else:
            path = p
            segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
            total = float(segments.sum())
            if total <= 1e-12:
                return replace(self, points=self.points.copy(), metadata=dict(self.metadata))
            n = max(2, int(np.ceil(total / step)) + 1)
            dists = np.linspace(0.0, total, n)
            closed = False

        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        out = np.column_stack([np.interp(dists, cum, path[:, 0]),
                               np.interp(dists, cum, path[:, 1])])
        return Stroke(
            points=out.astype(np.float32),
            closed=closed,
            plane_origin=self.plane_origin.copy(),
            plane_normal=self.plane_normal.copy(),
            metadata=dict(self.metadata),
        )

    def to_3d(self) -> np.ndarray:
        """Map 2D plane coordinates into world 3D; returns (N, 3) float32."""
        if self.is_empty:
            return np.zeros((0, 3), dtype=np.float32)
        u, v = _plane_basis(self.plane_normal)
        p = self.points.astype(np.float64)
        origin = self.plane_origin.astype(np.float64)
        out = origin[None, :] + p[:, 0:1] * u[None, :] + p[:, 1:2] * v[None, :]
        return out.astype(np.float32)


class StrokeCapture:
    """Incrementally collects 2D points on a drawing plane with distance filtering."""

    def __init__(
        self,
        min_distance: float = 0.005,
        plane_origin: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        plane_normal: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
    ) -> None:
        self.min_distance = _validate_nonneg(min_distance, "min_distance")
        self.plane_origin = _validate_vec3(plane_origin, "plane_origin")
        normal = _validate_vec3(plane_normal, "plane_normal")
        norm = float(np.linalg.norm(normal))
        if norm < _EPS:
            raise ValueError("plane_normal must be non-zero")
        self.plane_normal = (normal / norm).astype(np.float32)
        self._u, self._v = _plane_basis(self.plane_normal)
        self._points: list[np.ndarray] = []
        self._closed = False

    # ---- properties -------------------------------------------------------
    @property
    def points(self) -> np.ndarray:
        """Captured (N, 2) float32 points (a copy)."""
        if not self._points:
            return np.zeros((0, 2), dtype=np.float32)
        return np.asarray(self._points, dtype=np.float32).copy()

    @property
    def n_points(self) -> int:
        return len(self._points)

    @property
    def is_empty(self) -> bool:
        return not self._points

    @property
    def is_closed(self) -> bool:
        return self._closed and self.n_points >= 3

    # ---- capture ----------------------------------------------------------
    def add_point(self, p: Sequence[float] | np.ndarray) -> bool:
        """Add a 2D point if it is at least ``min_distance`` from the last one. Returns whether added."""
        arr = np.asarray(p, dtype=np.float32)
        if arr.size == 2 and arr.ndim == 1:
            arr = arr.reshape(2)
        if arr.shape != (2,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"p must be a finite (2,) point, got shape {arr.shape}")
        if self._points:
            gap = float(np.linalg.norm(arr.astype(np.float64)
                                       - self._points[-1].astype(np.float64)))
            if gap < self.min_distance:
                return False
        self._points.append(arr.astype(np.float32))
        return True

    def add_3d_point(self, p: Sequence[float] | np.ndarray) -> bool:
        """Project a world 3D point onto the drawing plane, then call ``add_point``."""
        arr = _validate_vec3(p, "p")
        d = arr.astype(np.float64) - self.plane_origin.astype(np.float64)
        x = float(np.dot(d, self._u.astype(np.float64)))
        y = float(np.dot(d, self._v.astype(np.float64)))
        return self.add_point(np.array([x, y], dtype=np.float32))

    def close_if_near(self, tol: float = 0.02) -> bool:
        """If the last point is within ``tol`` of the first, drop it and mark the capture closed."""
        tol = _validate_nonneg(tol, "tol")
        if self.n_points < 3:
            return False
        gap = float(np.linalg.norm(self._points[-1].astype(np.float64)
                                   - self._points[0].astype(np.float64)))
        if gap > tol:
            return False
        self._points.pop()
        self._closed = True
        return True

    def finish(self) -> Stroke:
        """Return a Stroke snapshot of the captured points; does not clear the capture."""
        return Stroke(
            points=self.points,
            closed=self._closed,
            plane_origin=self.plane_origin.copy(),
            plane_normal=self.plane_normal.copy(),
        )

    def reset(self) -> None:
        """Clear captured points and the closed flag."""
        self._points.clear()
        self._closed = False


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

    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    s = Stroke(pts)
    check("properties", s.n_points == 4 and not s.is_empty and not s.is_closed)
    check("bbox", np.allclose(s.bbox, [0, 0, 1, 1]))
    check("length open", abs(s.length - 3.0) < 1e-5)
    check("centroid open", np.allclose(s.centroid, [0.5, 0.5], atol=1e-5))
    check("to_3d default plane", np.allclose(s.to_3d(), np.column_stack([pts, np.zeros(4)])))

    closed = Stroke(pts.copy(), closed=True)
    check("is_closed", closed.is_closed and closed.closed)
    check("length closed includes closing edge", abs(closed.length - 4.0) < 1e-5)
    check("centroid closed", np.allclose(closed.centroid, [0.5, 0.5], atol=1e-5))
    check("close() drops duplicate endpoint",
          Stroke(np.vstack([pts, pts[:1]]), closed=False).close(1e-4).n_points == 4)

    resampled = closed.resample(0.1)
    segs = np.linalg.norm(np.diff(resampled.points.astype(np.float64), axis=0), axis=1)
    check("resample closed preserves loop & step",
          resampled.is_closed and len(resampled.points) >= 3
          and float(segs.max()) <= 0.1001 and abs(resampled.length - closed.length) < 0.05)
    open_res = Stroke(np.array([[0, 0], [3, 0]], dtype=np.float32)).resample(0.5)
    check("resample open keeps endpoints",
          np.allclose(open_res.points[0], [0, 0]) and np.allclose(open_res.points[-1], [3, 0])
          and open_res.n_points == 7)

    tilted = Stroke(pts, plane_origin=np.array([1, 2, 3]), plane_normal=np.array([0, 0, 2]))
    w3 = tilted.to_3d()
    check("to_3d applies origin and normalizes normal",
          np.allclose(tilted.plane_normal, [0, 0, 1])
          and np.allclose(w3[:, :2], pts + [1, 2]) and np.allclose(w3[:, 2], 3))
    oblique = Stroke(pts, plane_normal=np.array([1.0, 1.0, 0.0]))
    w_ob = oblique.to_3d()
    check("to_3d orthonormal basis preserves distances",
          abs(np.linalg.norm(w_ob[1] - w_ob[0]) - 1.0) < 1e-5
          and abs(float(np.dot(w_ob[1] - w_ob[0], oblique.plane_normal))) < 1e-5)

    cap = StrokeCapture(min_distance=0.1)
    check("capture min_distance filter",
          [cap.add_point(p) for p in [(0, 0), (0.05, 0), (0.2, 0), (0.3, 0)]] == [True, False, True, True])
    check("capture finish & reset", cap.finish().n_points == 3 and (cap.reset() or cap.is_empty))
    c_close = StrokeCapture(min_distance=0.0)
    for p in [(0, 0), (1, 0), (1, 1), (0.01, 0.01)]:
        c_close.add_point(p)
    check("capture close_if_near",
          c_close.close_if_near(0.02) and c_close.finish().closed
          and c_close.finish().n_points == 3
          and not StrokeCapture(min_distance=0.0).close_if_near(0.02))

    c3 = StrokeCapture(min_distance=0.01, plane_origin=np.array([0, 0, 1.0]),
                       plane_normal=np.array([0, 0, 1.0]))
    check("capture add_3d_point projects onto plane",
          c3.add_3d_point((2.0, -1.0, 5.0)) and np.allclose(c3.points, [[2.0, -1.0]], atol=1e-5))

    empty = Stroke(np.zeros((0, 2), dtype=np.float32))
    check("empty stroke", empty.is_empty and empty.n_points == 0
          and empty.length == 0.0 and empty.to_3d().shape == (0, 3))
    check("validation rejects bad shapes/values",
          raises_value_error(lambda: Stroke(np.zeros((3, 3))))
          and raises_value_error(lambda: Stroke(np.array([[0, np.nan]])))
          and raises_value_error(lambda: Stroke(pts, plane_normal=[0, 0, 0]))
          and raises_value_error(lambda: Stroke(pts).resample(0))
          and raises_value_error(lambda: Stroke(pts).close(-1))
          and raises_value_error(lambda: StrokeCapture(min_distance=-1)))

    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
