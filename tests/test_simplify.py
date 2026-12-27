"""Tests for mirage.draw.simplify (RDP polyline and stroke simplification)."""
from __future__ import annotations

import numpy as np
import pytest

from mirage.draw.simplify import rdp, simplify_path, simplify_stroke
from mirage.draw.stroke import Stroke


def test_rdp_removes_collinear_points() -> None:
    pts = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], dtype=np.float32)
    out = rdp(pts, 0.01)
    assert np.allclose(out, [[0, 0], [4, 0]])
    assert out.dtype == np.float32


def test_rdp_keeps_corners_and_respects_epsilon() -> None:
    pts = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=np.float32)
    assert len(rdp(pts, 0.01)) == 4
    noisy = np.array([[0, 0], [1, 0.05], [2, 0], [2, 2]], dtype=np.float32)
    assert len(rdp(noisy, 0.01)) == 4
    simplified = rdp(noisy, 0.2)
    assert len(simplified) == 3
    assert np.allclose(simplified[0], noisy[0]) and np.allclose(simplified[-1], noisy[-1])


def test_rdp_handles_short_and_degenerate_inputs() -> None:
    assert len(rdp(np.array([[1, 2]], dtype=np.float32), 0.1)) == 1
    two = np.array([[0, 0], [1, 1]], dtype=np.float32)
    assert np.allclose(rdp(two, 10.0), two)  # endpoints always kept
    repeated = np.zeros((6, 2), dtype=np.float32)
    out = rdp(repeated, 0.01)
    assert len(out) == 2 and np.allclose(out, 0.0)
    pts3 = np.array([[0, 0, 0], [0.5, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert len(rdp(pts3, 0.01)) == 2


def test_rdp_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        rdp(np.zeros((3, 2)), -1.0)
    with pytest.raises(ValueError):
        rdp(np.zeros((3, 2)), float("nan"))
    with pytest.raises(ValueError):
        rdp(np.zeros((3, 4)), 0.1)
    with pytest.raises(ValueError):
        bad = np.zeros((3, 2))
        bad[1, 0] = np.inf
        rdp(bad, 0.1)


def test_closed_stroke_simplification_keeps_polygon() -> None:
    # Square with dense points along each edge.
    edges = []
    for t in np.linspace(0.0, 1.0, 11):
        edges.append((t, 0.0))
    for t in np.linspace(0.0, 1.0, 11):
        edges.append((1.0, t))
    for t in np.linspace(0.0, 1.0, 11):
        edges.append((1.0 - t, 1.0))
    for t in np.linspace(0.0, 1.0, 10):
        edges.append((0.0, 1.0 - t))
    stroke = Stroke(np.asarray(edges, dtype=np.float32), closed=True)
    out = simplify_stroke(stroke, epsilon=0.01)
    assert out.is_closed and out.n_points == 4
    corners = {(round(float(x), 3), round(float(y), 3)) for x, y in out.points}
    assert corners == {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}


def test_simplify_stroke_preserves_frame_and_metadata() -> None:
    pts = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    stroke = Stroke(
        pts,
        closed=False,
        plane_origin=(1.0, 2.0, 3.0),
        plane_normal=(0.0, 1.0, 0.0),
        metadata={"tag": "x"},
    )
    out = simplify_stroke(stroke, 0.05)
    assert len(out.points) == 2
    assert np.allclose(out.plane_origin, [1.0, 2.0, 3.0])
    assert np.allclose(out.plane_normal, [0.0, 1.0, 0.0])
    assert out.metadata == {"tag": "x"}
    assert simplify_path is simplify_stroke


def test_simplify_stroke_degenerate_closed_never_below_triangle() -> None:
    # Nearly-collinear closed loop: must still return >= 3 vertices when closed.
    pts = np.array([[0, 0], [0.5, 0.0001], [1, 0], [0.5, -0.0001]], dtype=np.float32)
    stroke = Stroke(pts, closed=True)
    out = simplify_stroke(stroke, epsilon=10.0)
    assert out.is_closed and out.n_points >= 3


def test_simplify_stroke_rejects_bad_epsilon_and_short_strokes_pass_through() -> None:
    stroke = Stroke(np.array([[0, 0], [1, 1]], dtype=np.float32))
    assert len(simplify_stroke(stroke, 0.01).points) == 2
    with pytest.raises(ValueError):
        simplify_stroke(stroke, -0.5)
