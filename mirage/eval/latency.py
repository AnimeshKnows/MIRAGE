"""Per-stage and end-to-end frame latency statistics.

Invalid measurements (non-finite or negative milliseconds) are ignored rather
than raising, so one bad reading cannot crash a live session; `record()` returns
False and `ignored` counts them. Non-finite or non-increasing frame timestamps
are likewise ignored.

`record_frame(timestamp, **stage_ms)` records each named stage and stores the
observed frame-to-frame interval (in ms) under the `"total"` stage; an explicit
`total_ms` keyword overrides that interval when the caller measures end-to-end
latency directly. `fps` is computed from the accepted frame timestamps.

Self-test:  python -m mirage.eval.latency
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


def _stats(values: list[float]) -> Dict[str, Optional[float]]:
    """Mean / percentiles / max for a non-empty sample list, or None-filled stats."""
    if not values:
        return {"mean": None, "p50": None, "p95": None, "p99": None, "max": None, "count": 0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "count": int(len(a)),
    }


def _valid_ms(ms: float) -> bool:
    try:
        v = float(ms)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v >= 0.0


@dataclass
class StageTiming:
    """Collects timing samples in milliseconds for one named pipeline stage."""

    name: str
    samples: list[float] = field(default_factory=list)
    rejected: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("stage name must be a non-empty string")

    def record(self, ms: float) -> bool:
        """Add one measurement. Returns False (and increments `rejected`) if invalid."""
        if not _valid_ms(ms):
            self.rejected += 1
            return False
        self.samples.append(float(ms))
        return True

    def summary(self) -> Dict[str, Optional[float]]:
        """mean, p50, p95, p99, max, count (all None when no valid samples)."""
        return _stats(self.samples)

    def reset(self) -> None:
        self.samples.clear()
        self.rejected = 0


@dataclass
class LatencyTracker:
    """Tracks per-stage timings plus total frame time and FPS from frame timestamps."""

    stages: Dict[str, StageTiming] = field(default_factory=dict)
    frame_timestamps: list[float] = field(default_factory=list)
    ignored: int = 0
    _last_timestamp: Optional[float] = field(default=None, init=False, repr=False)
    _last_frame: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False)

    def record(self, stage: str, ms: float) -> bool:
        """Record one measurement for `stage`. Invalid values are ignored (returns False)."""
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("stage name must be a non-empty string")
        timing = self.stages.get(stage)
        if timing is None:
            timing = StageTiming(stage)
            self.stages[stage] = timing
        return timing.record(ms)

    def record_frame(self, timestamp: float, *, total_ms: Optional[float] = None,
                     **stage_ms: float) -> bool:
        """Record one frame's stage timings and its timestamp (seconds).

        The `"total"` stage receives `total_ms` if given, else the interval from
        the previous accepted timestamp (in ms). Returns False if the timestamp is
        non-finite or does not advance.
        """
        try:
            t = float(timestamp)
        except (TypeError, ValueError):
            self.ignored += 1
            return False
        if not math.isfinite(t) or (self._last_timestamp is not None and t <= self._last_timestamp):
            self.ignored += 1
            return False

        interval_ms = None if self._last_timestamp is None else (t - self._last_timestamp) * 1000.0
        self.frame_timestamps.append(t)
        self._last_timestamp = t

        recorded: Dict[str, float] = {}
        for stage, ms in stage_ms.items():
            if self.record(stage, ms):
                recorded[stage] = float(ms)
        total = total_ms if total_ms is not None else interval_ms
        if total is not None and self.record("total", total):
            recorded["total"] = float(total)

        self._last_frame = {"timestamp": t, "total_ms": float(total) if total is not None else None,
                            "stages": recorded}
        return True

    def frame(self) -> Optional[Dict[str, Any]]:
        """Snapshot of the most recently recorded frame, or None before the first frame."""
        if self._last_frame is None:
            return None
        return {"timestamp": self._last_frame["timestamp"], "total_ms": self._last_frame["total_ms"],
                "stages": dict(self._last_frame["stages"])}

    def fps(self) -> Optional[float]:
        """Average FPS from the first to the last accepted frame timestamp."""
        ts = self.frame_timestamps
        if len(ts) < 2:
            return None
        span = ts[-1] - ts[0]
        if span <= 0.0 or not math.isfinite(span):
            return None
        return (len(ts) - 1) / span

    def summary(self) -> Dict[str, Any]:
        """Per-stage stats, the `"total"` frame-time stats, and timestamp-derived `fps`."""
        stages = {name: timing.summary() for name, timing in sorted(self.stages.items())}
        stages.setdefault("total", _stats([]))
        rejected = sum(t.rejected for t in self.stages.values())
        return {
            "stages": stages,
            "total": stages["total"],
            "fps": self.fps(),
            "frames": len(self.frame_timestamps),
            "ignored": self.ignored + rejected,
        }

    def reset(self) -> None:
        self.stages.clear()
        self.frame_timestamps.clear()
        self.ignored = 0
        self._last_timestamp = None
        self._last_frame = None


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    tr = LatencyTracker()
    check("empty summary has no numbers", tr.summary()["fps"] is None
          and tr.summary()["total"]["count"] == 0 and tr.frame() is None)

    # 30 FPS for 30 frames: frame interval ~33.333 ms
    for i in range(30):
        tr.record_frame(i / 30.0, tracking=2.0 + (i % 3), model=8.0 + (i % 2))
    s = tr.summary()
    check("fps from frame timestamps", s["fps"] is not None and abs(s["fps"] - 30.0) < 1e-6,
          f"({s['fps']:.2f})")
    check("total frame time from timestamp intervals",
          s["total"]["count"] == 29 and abs(s["total"]["mean"] - 1000.0 / 30.0) < 1e-6
          and abs(s["total"]["p50"] - 1000.0 / 30.0) < 1e-6)
    check("stage stats have mean/p50/p95/p99/max/count",
          set(s["stages"]["model"]) == {"mean", "p50", "p95", "p99", "max", "count"}
          and s["stages"]["model"]["count"] == 30 and abs(s["stages"]["model"]["mean"] - 8.5) < 1e-9
          and s["stages"]["model"]["max"] == 9.0 and s["stages"]["model"]["p99"] == 9.0)
    check("frame() returns last frame snapshot", tr.frame() is not None
          and tr.frame()["stages"]["model"] == 9.0 and tr.frame()["total_ms"] is not None)

    tr.record("render", 4.0)
    tr.record("render", float("nan"))
    tr.record("render", -1.0)
    tr.record("render", float("inf"))
    check("invalid ms ignored cleanly", tr.stages["render"].summary()["count"] == 1
          and tr.stages["render"].rejected == 3 and s["ignored"] == 0
          and tr.summary()["ignored"] == 3)
    check("record_frame rejects non-increasing / non-finite timestamps",
          not tr.record_frame(29 / 30.0, model=1.0)
          and not tr.record_frame(float("nan"), model=1.0)
          and tr.frame()["timestamp"] == 29 / 30.0)

    explicit = LatencyTracker()
    explicit.record_frame(1.0, total_ms=40.0, inference=5.0)
    explicit.record_frame(2.0, total_ms=35.0, inference=7.0)
    check("explicit total_ms overrides timestamp interval",
          explicit.summary()["total"]["count"] == 2
          and abs(explicit.summary()["total"]["mean"] - 37.5) < 1e-9
          and abs(explicit.summary()["fps"] - 1.0) < 1e-9)

    st = StageTiming("single")
    check("zero is a valid measurement", st.record(0.0) and st.summary()["max"] == 0.0)
    for bad in ("", "   "):
        try:
            StageTiming(bad)
            check(f"empty stage name {bad!r} raises", False)
        except ValueError:
            check(f"empty stage name {bad!r} raises", True)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
