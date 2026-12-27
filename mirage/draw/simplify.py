"""Iterative Ramer-Douglas-Peucker simplification for 2D/3D polylines and strokes.

Self-test:  python -m mirage.draw.simplify
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from .stroke import Stroke

_EPS = 1e-12


def _as_points(points: Any) -> np.ndarray:
    """Validate finite (N, 2) or (N, 3) input; return float32 copy."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"points must have shape (N, 2) or (N, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("points must be finite")
    return arr.copy()


def _validate_epsilon(epsilon: float) -> float:
    val = float(epsilon)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"epsilon must be finite and >= 0, got {epsilon!r}")
    return val


def rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification of a (N, 2) or (N, 3) polyline.

    Distances are measured to the *segment* (clamped projection), which also handles
    zero-length segments cleanly. Returns a float32 array of retained vertices.
    """
    pts = _as_points(points)
    eps = _validate_epsilon(epsilon)
    n = len(pts)
    if n <= 2:
        return pts

    p = pts.astype(np.float64)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        start, end = stack.pop()
        if end - start <= 1:
            continue
        a = p[start]
        b = p[end]
        ab = b - a
        seg = p[start + 1:end]
        denom = float(np.dot(ab, ab))
        if denom <= _EPS:
            dists = np.linalg.norm(seg - a, axis=1)
        else:
            t = np.clip(np.dot(seg - a, ab) / denom, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
            dists = np.linalg.norm(seg - proj, axis=1)
        idx = int(np.argmax(dists)) + start + 1
        if float(dists[idx - start - 1]) > eps:
            keep[idx] = True
            stack.append((start, idx))
            stack.append((idx, end))

    return pts[keep].copy()


def _dedupe_loop(points: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Drop consecutive (and wrap-around) duplicate vertices from a closed loop."""
    if len(points) == 0:
        return points.copy()
    p = points.astype(np.float64)
    scale = max(float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))), 1e-9)
    limit = tol * max(scale, 1.0)
    out = [p[0]]
    for q in p[1:]:
        if float(np.linalg.norm(q - out[-1])) > limit:
            out.append(q)
    while len(out) > 1 and float(np.linalg.norm(out[-1] - out[0])) <= limit:
        out.pop()
    return np.asarray(out, dtype=np.float32)


def _farthest_pair(p: np.ndarray) -> tuple[int, int]:
    """Indices of the most distant pair of points (O(N^2), vectorized in row chunks)."""
    n = len(p)
    best_dist = -1.0
    best = (0, min(1, n - 1))
    chunk = 128
    for i in range(0, n, chunk):
        diff = p[i:i + chunk, None, :] - p[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        for k in range(i, min(i + chunk, n)):
            row = d2[k - i]
            j = int(np.argmax(row))
            if row[j] > best_dist:
                best_dist = float(row[j])
                best = (k, j)
    return best


def _minimum_subset(points: np.ndarray, min_count: int, closed: bool) -> np.ndarray:
    """Fallback that guarantees at least ``min_count`` vertices on the original polyline."""
    n = len(points)
    if n <= min_count:
        return points.copy()
    if closed and n >= 3:
        i, j = _farthest_pair(points.astype(np.float64))
        i, j = sorted((i, j))
        # Add the vertex farthest from the chord (i, j) to form a triangle.
        a, b = points[i].astype(np.float64), points[j].astype(np.float64)
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom > _EPS:
            seg = points.astype(np.float64) - a
            t = np.clip(np.dot(seg, ab) / denom, 0.0, 1.0)
            d = np.linalg.norm(seg - t[:, None] * ab[None, :], axis=1)
        else:
            d = np.linalg.norm(points.astype(np.float64) - a, axis=1)
        d[i] = d[j] = -1.0
        k = int(np.argmax(d))
        order = sorted({i, j, k})
        return points[order].copy()
    idx = np.unique(np.linspace(0, n - 1, min_count, dtype=int))
    return points[idx].copy()


def simplify_stroke(stroke: Stroke, epsilon: float = 0.01) -> Stroke:
    """Simplify ``stroke`` with RDP, preserving its plane frame and closedness.

    Closed loops are split at the farthest pair of vertices into two open chains,
    simplified separately, then rejoined. A closed result always has >= 3 points.
    """
    eps = _validate_epsilon(epsilon)
    meta = dict(stroke.metadata)
    pts = stroke.points
    closed = stroke.is_closed

    if stroke.n_points < 3 or (not closed and stroke.n_points <= 2):
        return Stroke(
            points=pts.copy(),
            closed=stroke.closed,
            plane_origin=stroke.plane_origin.copy(),
            plane_normal=stroke.plane_normal.copy(),
            metadata=meta,
        )

    if closed:
        loop = pts.copy()
        gap = float(np.linalg.norm(loop[-1].astype(np.float64) - loop[0].astype(np.float64)))
        if gap <= max(eps, 1e-7) * 10.0:
            loop = loop[:-1]  # drop duplicated closing vertex before splitting
        if len(loop) < 3:
            loop = pts.copy()
        loop = _dedupe_loop(loop)
        if len(loop) < 3:
            return Stroke(
                points=pts.copy(), closed=True,
                plane_origin=stroke.plane_origin.copy(),
                plane_normal=stroke.plane_normal.copy(),
                metadata=meta,
            )
        i, j = _farthest_pair(loop)
        if i > j:
            i, j = j, i
        if i == j:
            j = min(i + 1, len(loop) - 1)
        chain_a = np.vstack([loop[i:j + 1], loop[i:i + 1]])  # i -> ... -> j -> i
        chain_b = np.vstack([loop[j:], loop[:i + 1]])        # j -> ... -> i
        simp_a = rdp(chain_a, eps)
        simp_b = rdp(chain_b, eps)
        merged = _dedupe_loop(np.vstack([simp_a[:-1], simp_b[:-1]]))
        if len(merged) < 3:
            merged = _minimum_subset(loop, 3, closed=True)
        out_pts = merged.astype(np.float32)
        out_closed = True
    else:
        out_pts = rdp(pts, eps)
        out_closed = False

    return Stroke(
        points=out_pts,
        closed=out_closed,
        plane_origin=stroke.plane_origin.copy(),
        plane_normal=stroke.plane_normal.copy(),
        metadata=meta,
    )


simplify_path = simplify_stroke  # alias for callers working with plain paths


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

    line = np.linspace(0.0, 10.0, 1001, dtype=np.float32)
    straight = np.column_stack([line, np.zeros_like(line)])
    check("collinear line reduces to endpoints", np.array_equal(rdp(straight, 0.01), straight[[0, -1]]))

    t = np.linspace(0.0, 1.0, 501, dtype=np.float32)
    noisy = np.column_stack([t, 0.05 * np.sin(2 * np.pi * t) + 0.3 * np.exp(-((t - 0.5) / 0.05) ** 2)])
    simp = rdp(noisy, 0.02)
    check("rdp preserves endpoints and reduces points",
          len(simp) < len(noisy) and np.allclose(simp[0], noisy[0]) and np.allclose(simp[-1], noisy[-1]))
    # Every original point must lie within epsilon of some simplified segment.
    p = noisy.astype(np.float64)
    s = simp.astype(np.float64)
    nearest = np.full(len(p), np.inf)
    for k in range(len(s) - 1):
        a, b = s[k], s[k + 1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        d = p - a
        t = np.clip((d @ ab) / denom, 0.0, 1.0) if denom > 1e-12 else np.zeros(len(p))
        nearest = np.minimum(nearest, np.linalg.norm(d - t[:, None] * ab[None, :], axis=1))
    check("rdp error bounded by epsilon", float(nearest.max()) <= 0.02 + 1e-5)

    zig3 = np.column_stack([noisy, 0.01 * np.cos(4 * np.pi * t)])
    check("rdp handles (N, 3)", rdp(zig3, 0.02).shape[1] == 3 and len(rdp(zig3, 0.02)) < len(zig3))
    check("epsilon=0 keeps off-line points", len(rdp(noisy, 0.0)) > 2)
    check("empty/short input", rdp(np.zeros((0, 2)), 0.1).shape == (0, 2)
          and len(rdp(straight[:2], 0.1)) == 2)

    big = np.column_stack([np.linspace(0, 100, 50_000, dtype=np.float32),
                           np.zeros(50_000, dtype=np.float32)])
    big[25_000, 1] = 1.0
    big_simp = rdp(big, 0.01)
    check("iterative rdp has no recursion limit",
          3 <= len(big_simp) <= 6 and abs(float(big_simp[:, 1].max()) - 1.0) < 1e-5)

    theta = np.linspace(0, 2 * np.pi, 721, dtype=np.float32)[:-1]
    circle = np.column_stack([np.cos(theta), np.sin(theta)]).astype(np.float32)
    s = Stroke(circle, closed=True, plane_origin=np.array([1, 2, 3.0]),
               plane_normal=np.array([0, 1, 0.0]), metadata={"source": "test"})
    cs = simplify_stroke(s, epsilon=0.01)
    check("simplify_stroke preserves closedness, frame, metadata",
          cs.is_closed and cs.n_points >= 3 and cs.n_points < s.n_points
          and np.allclose(cs.plane_origin, s.plane_origin)
          and np.allclose(cs.plane_normal, s.plane_normal)
          and cs.metadata == s.metadata)
    ccw_square = Stroke(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), closed=True)
    rough = Stroke(np.repeat(ccw_square.points, 20, axis=0), closed=True)
    rs = simplify_stroke(rough, epsilon=0.001)
    check("closed loop splitting keeps square vertices",
          rs.is_closed and rs.n_points >= 3 and abs(rs.length - 4.0) < 0.05)
    exact = simplify_stroke(ccw_square, 0.0)
    coarse = simplify_stroke(ccw_square, 100.0)
    check("closed loop dedupes split point and keeps >= 3 points",
          exact.n_points == 4 and coarse.n_points == 3 and coarse.is_closed)
    check("simplify_path is alias", simplify_path is simplify_stroke)
    check("validation rejects bad epsilon / non-finite / bad shape",
          raises_value_error(lambda: rdp(straight, -0.1))
          and raises_value_error(lambda: rdp(np.array([[0, np.inf]]), 0.1))
          and raises_value_error(lambda: rdp(np.zeros((3, 4)), 0.1))
          and raises_value_error(lambda: simplify_stroke(ccw_square, np.nan)))
    check("empty stroke passes through", simplify_stroke(Stroke(np.zeros((0, 2)))).is_empty)

    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
