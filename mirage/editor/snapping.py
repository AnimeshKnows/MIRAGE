"""Grid and angle snapping helpers for the editor's transform tools.

All inputs are validated (finite values, strictly positive steps); snapping is
disabled by passing enabled=False to the vector helpers, which then still return
a validated float64 copy of the input.

Self-test: python -m mirage.editor.snapping
"""
from __future__ import annotations

import math
import sys
from typing import List, Sequence

import numpy as np


def _step(step: float, name: str = "step") -> float:
    value = float(step)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {step!r}")
    return value


def _vec3(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr.copy()


def snap_value(value: float, step: float) -> float:
    """Round a scalar to the nearest multiple of step."""
    s = _step(step)
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"value must be finite, got {value!r}")
    return round(v / s) * s + 0.0  # +0.0 normalizes -0.0 to 0.0


def snap_point(point: Sequence[float] | np.ndarray, step: float) -> np.ndarray:
    """Snap each component of a 3D point to the grid step."""
    arr = _vec3(point, "point")
    s = _step(step)
    return np.array([snap_value(float(x), s) for x in arr], dtype=np.float64)


def snap_angle(radians: float, degrees_step: float = 15.0) -> float:
    """Snap an angle (radians) to the nearest multiple of degrees_step degrees."""
    dstep = _step(degrees_step, "degrees_step")
    v = float(radians)
    if not math.isfinite(v):
        raise ValueError(f"radians must be finite, got {radians!r}")
    return math.radians(snap_value(math.degrees(v), dstep))


def snap_position(
    position: Sequence[float] | np.ndarray,
    step: float = 0.25,
    enabled: bool = True,
) -> np.ndarray:
    """Snap a position vector to step, or return it unchanged if disabled."""
    arr = _vec3(position, "position")
    if not enabled:
        return arr
    return snap_point(arr, step)


def snap_scale(
    scale: Sequence[float] | np.ndarray,
    step: float = 0.25,
    enabled: bool = True,
) -> np.ndarray:
    """Snap a scale vector to step, or return it unchanged if disabled."""
    arr = _vec3(scale, "scale")
    if not enabled:
        return arr
    return snap_point(arr, step)


def snap_rotation(
    rotation: Sequence[float] | np.ndarray,
    degrees_step: float = 15.0,
    enabled: bool = True,
) -> np.ndarray:
    """Snap XYZ Euler rotation (radians) to degrees_step increments."""
    arr = _vec3(rotation, "rotation")
    if not enabled:
        return arr
    return np.array([snap_angle(float(x), degrees_step) for x in arr], dtype=np.float64)


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    check("snap_value basic", snap_value(1.2, 0.25) == 1.25 and snap_value(1.1, 0.25) == 1.0)
    check("snap_value negative", snap_value(-1.2, 0.25) == -1.25)
    check("snap_value zero from tiny negative", snap_value(-0.01, 0.25) == 0.0)
    check("snap_point", np.allclose(snap_point([0.3, -0.6, 2.2], 0.5), [0.5, -0.5, 2.0]))
    check("snap_angle 15 deg", np.isclose(math.degrees(snap_angle(math.radians(22.0), 15.0)), 15.0))
    check("snap_angle 105 deg", np.isclose(math.degrees(snap_angle(math.radians(100.0))), 105.0))
    check("snap_position default step", np.allclose(snap_position([0.3, 0.6, -0.1]), [0.25, 0.5, 0.0]))
    check("snap_scale default step", np.allclose(snap_scale([1.1, 2.3, 0.4]), [1.0, 2.25, 0.5]))
    check("snap_rotation default step", np.allclose(
        np.degrees(snap_rotation(np.radians([14.0, 37.0, -80.0]))), [15.0, 30.0, -75.0]))
    check("snap_rotation custom step", np.allclose(
        np.degrees(snap_rotation(np.radians([40.0, 0.0, 0.0]), 45.0)), [45.0, 0.0, 0.0]))

    pos = np.array([0.13, 1.27, -0.42])
    out = snap_position(pos, enabled=False)
    check("disabled returns unchanged copy", np.array_equal(out, pos) and not np.shares_memory(out, pos))
    check("disabled scale/rotation", np.array_equal(snap_scale([0.13, 1.27, -0.42], enabled=False), pos)
          and np.allclose(snap_rotation([0.13, 1.27, -0.42], enabled=False), pos))

    bad_calls = {
        "step <= 0": lambda: snap_value(1.0, 0.0),
        "negative step": lambda: snap_point([0, 0, 0], -0.5),
        "nan step": lambda: snap_angle(0.1, float("nan")),
        "inf step": lambda: snap_position([0, 0, 0], float("inf")),
        "nan value": lambda: snap_value(float("nan"), 0.25),
        "inf angle": lambda: snap_angle(float("inf")),
        "bad point shape": lambda: snap_point([1.0, 2.0], 0.25),
        "nan vector": lambda: snap_scale([1.0, float("nan"), 2.0], enabled=False),
        "bad rotation shape": lambda: snap_rotation([[0.0, 0.0, 0.0]], enabled=False),
    }
    for label, fn in bad_calls.items():
        try:
            fn()
            check(f"{label} raises", False)
        except ValueError:
            check(f"{label} raises", True)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
