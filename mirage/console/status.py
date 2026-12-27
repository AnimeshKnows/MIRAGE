"""Compact console status line/summary for the editor.

Self-test:  python -m mirage.console.status
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from mirage.gesture.events import EventType, Gesture, GestureEvent, Hand


def _fmt(value: Optional[float], suffix: str = "") -> str:
    return "  n/a" if value is None else f"{value:5.1f}{suffix}"


@dataclass
class StatusBar:
    """Formats scene, selection, gesture and performance state as plain text."""

    n_objects: int = 0
    n_visible: int = 0
    selected: list[str] = field(default_factory=list)
    undo_depth: int = 0
    redo_depth: int = 0
    active_gesture: Optional[str] = None
    last_event: Optional[GestureEvent] = None
    fps: Optional[float] = None
    inference_ms: Optional[float] = None
    false_triggers_per_min: Optional[float] = None
    snap_enabled: bool = True
    snap_step: float = 0.25
    holo_enabled: bool = True
    hints: Sequence[str] = ()

    def lines(self) -> list[str]:
        gesture = self.active_gesture or "idle"
        sel = ", ".join(self.selected) if self.selected else "-"
        ev = (
            f"{self.last_event.type.value}/{self.last_event.gesture.value}"
            f"({self.last_event.hand.value})"
            if self.last_event is not None else "-"
        )
        return [
            f"objects {self.n_objects} (visible {self.n_visible}) | selected [{sel}] | "
            f"undo {self.undo_depth} redo {self.redo_depth}",
            f"gesture {gesture:10s} | last event {ev} | "
            f"fps {_fmt(self.fps)} | infer {_fmt(self.inference_ms, ' ms')} | "
            f"false triggers {_fmt(self.false_triggers_per_min, '/min')}",
            f"snap {'ON' if self.snap_enabled else 'OFF'} ({self.snap_step:g}) | "
            f"holo {'ON' if self.holo_enabled else 'OFF'}"
            + (f" | {' '.join(self.hints)}" if self.hints else ""),
        ]

    def render(self) -> str:
        return "\n".join(self.lines())

    def print(self) -> None:
        from rich.console import Console
        Console().print(self.render())

    def __str__(self) -> str:
        return self.render()


def status_from_state(
    scene: Any,
    selection: Any,
    stack: Any,
    *,
    active_gesture: Optional[str] = None,
    last_event: Optional[GestureEvent] = None,
    fps: Optional[float] = None,
    inference_ms: Optional[float] = None,
    false_triggers_per_min: Optional[float] = None,
    snap_enabled: bool = True,
    snap_step: float = 0.25,
    holo_enabled: bool = True,
    hints: Sequence[str] = (),
) -> StatusBar:
    """Build a StatusBar from the editor's core objects (duck-typed)."""
    visible = sum(1 for obj in scene.visible_objects()) if hasattr(scene, "visible_objects") else len(scene)
    ids = list(selection.ids) if hasattr(selection, "ids") else list(selection)
    undo_list = getattr(stack, "undo_stack", getattr(stack, "_undo", ()))
    redo_list = getattr(stack, "redo_stack", getattr(stack, "_redo", ()))
    undo = len(undo_list)
    redo = len(redo_list)
    return StatusBar(
        n_objects=len(scene),
        n_visible=visible,
        selected=[str(i) for i in ids],
        undo_depth=undo,
        redo_depth=redo,
        active_gesture=active_gesture,
        last_event=last_event,
        fps=fps,
        inference_ms=inference_ms,
        false_triggers_per_min=false_triggers_per_min,
        snap_enabled=snap_enabled,
        snap_step=snap_step,
        holo_enabled=holo_enabled,
        hints=hints,
    )


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    bar = StatusBar(n_objects=3, n_visible=2, selected=["obj-1"], undo_depth=2,
                    redo_depth=1, fps=29.7, inference_ms=8.4, false_triggers_per_min=0.5)
    text = bar.render()
    check("renders core stats", "objects 3 (visible 2)" in text and "selected [obj-1]" in text)
    check("renders performance", "29.7" in text and "8.4 ms" in text and "0.5/min" in text)
    check("renders toggles", "snap ON" in text and "holo ON" in text)
    check("without numbers shows n/a", "n/a" in StatusBar().render())

    ev = GestureEvent(type=EventType.START, gesture=Gesture.PINCH, hand=Hand.RIGHT, timestamp=1.0)
    text2 = StatusBar(active_gesture="pinch", last_event=ev).render()
    check("renders gesture and event", "gesture pinch" in text2 and "start/pinch(right)" in text2)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
