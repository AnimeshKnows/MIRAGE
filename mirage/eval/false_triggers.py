"""Count gesture activations fired during idle periods ("false triggers").

A false trigger is a START or TRIGGER event for an active gesture while no
gesture was active (the idle period). HOLD keeps the current activation alive
without adding false triggers; END (or an event for `idle_gesture`) returns to
idle. `idle_seconds` is accumulated from the timestamps between consecutive
accepted events that occurred while nothing was active; no idle time is
inferred before the first event or after the last one. Events with non-finite
or out-of-order timestamps are ignored, so a jittery monotonic clock cannot
produce negative durations or bogus rates.

`missed_triggers` counts END events for which no matching START was seen: that
activation began silently (e.g. with HOLD), so it could not be judged as a
false trigger. Feed IDLE events to delimit idle periods explicitly, and use
`active_gestures` to restrict which gestures count as active commands.

Self-test:  python -m mirage.eval.false_triggers
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Set

from ..gesture.events import EventType, Gesture, GestureEvent


@dataclass
class FalseTriggerCounter:
    """Incremental counter fed by the stream of gestures events from the state machine.

    Args:
        idle_gesture: Gesture representing "nothing active" (never a false trigger).
        active_gestures: Gestures the editor treats as active commands. Defaults to
            every gesture except `idle_gesture`. START/HOLD/END for these gestures
            drive the active state; TRIGGER is one-shot (swipe) and never persists.
    """

    idle_gesture: Gesture = Gesture.IDLE
    active_gestures: Optional[Set[Gesture]] = None
    false_triggers: int = 0
    missed_triggers: int = 0
    idle_seconds: float = 0.0
    events_seen: int = 0
    ignored_events: int = 0
    per_gesture: Dict[str, int] = field(default_factory=dict)
    _last_t: Optional[float] = field(default=None, init=False, repr=False)
    _active: Optional[Gesture] = field(default=None, init=False, repr=False)
    _start_seen: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.idle_gesture = Gesture(self.idle_gesture)
        if self.active_gestures is None:
            self.active_gestures = {g for g in Gesture if g is not self.idle_gesture}
        else:
            self.active_gestures = {Gesture(g) for g in self.active_gestures}
        for g in sorted(self.active_gestures, key=lambda x: x.value):
            self.per_gesture.setdefault(g.value, 0)

    @property
    def active(self) -> Optional[Gesture]:
        """Gesture currently considered active, or None during an idle period."""
        return self._active

    def reset(self) -> None:
        """Clear all counters and state."""
        self.false_triggers = 0
        self.missed_triggers = 0
        self.idle_seconds = 0.0
        self.events_seen = 0
        self.ignored_events = 0
        self.per_gesture = {g.value: 0 for g in sorted(self.active_gestures or (), key=lambda x: x.value)}
        self._last_t = None
        self._active = None
        self._start_seen = False

    def feed_events(self, events: Iterable[GestureEvent]) -> "FalseTriggerCounter":
        """Feed an iterable of events in chronological order. Returns self."""
        for event in events:
            self.feed(event)
        return self

    def feed(self, event: GestureEvent) -> None:
        """Consume one gesture event."""
        t = float(event.timestamp)
        if not math.isfinite(t) or (self._last_t is not None and t < self._last_t - 1e-9):
            self.ignored_events += 1
            return

        self.events_seen += 1
        # The interval since the previous event was idle iff nothing was active then.
        if self._last_t is not None and self._active is None:
            self.idle_seconds += max(0.0, t - self._last_t)
        self._last_t = t

        g = event.gesture
        if g == self.idle_gesture:
            self._close_active()
            return
        if g not in (self.active_gestures or ()):
            return

        etype = event.type
        if etype is EventType.START:
            if self._active is None:
                self._count_false_trigger(g)
            self._active = g
            self._start_seen = True
        elif etype is EventType.TRIGGER:
            # One-shot action (e.g. swipe): false if fired while no gesture is active.
            if self._active is None:
                self._count_false_trigger(g)
        elif etype is EventType.HOLD:
            if self._active is not g:
                # Active without a START: the beginning of this activation was missed.
                self._active = g
                self._start_seen = False
        elif etype is EventType.END:
            if not self._start_seen:
                self.missed_triggers += 1
            self._close_active()

    def rate_per_minute(self) -> Optional[float]:
        """False triggers per minute of observed idle time, or None if no idle time."""
        if self.idle_seconds <= 0.0:
            return None
        return self.false_triggers / (self.idle_seconds / 60.0)

    def report(self) -> Dict[str, Any]:
        """Plain, JSON-serializable summary of the observed event stream."""
        return {
            "false_triggers": self.false_triggers,
            "per_gesture": dict(self.per_gesture),
            "missed_triggers": self.missed_triggers,
            "idle_seconds": round(self.idle_seconds, 6),
            "rate_per_minute": self.rate_per_minute(),
            "events_seen": self.events_seen,
            "ignored_events": self.ignored_events,
        }

    def _count_false_trigger(self, gesture: Gesture) -> None:
        self.false_triggers += 1
        self.per_gesture[gesture.value] = self.per_gesture.get(gesture.value, 0) + 1

    def _close_active(self) -> None:
        self._active = None
        self._start_seen = False


def count_from_events(
    events: Iterable[GestureEvent],
    *,
    idle_gesture: Gesture = Gesture.IDLE,
    active_gestures: Optional[Set[Gesture]] = None,
) -> Dict[str, Any]:
    """Convenience wrapper: count false triggers in `events` and return the report dict."""
    return FalseTriggerCounter(idle_gesture, active_gestures).feed_events(events).report()


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    from types import SimpleNamespace

    from ..gesture.events import Hand

    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    def ev(etype: EventType, gesture: Gesture, t: float, hand: Hand = Hand.RIGHT) -> GestureEvent:
        return GestureEvent(type=etype, gesture=gesture, hand=hand, timestamp=t)

    simple = [
        ev(EventType.START, Gesture.POINT, 0.0),
        ev(EventType.HOLD, Gesture.POINT, 0.5),
        ev(EventType.END, Gesture.POINT, 1.0),
        ev(EventType.START, Gesture.PINCH, 5.0),
        ev(EventType.END, Gesture.PINCH, 5.5),
    ]
    r = count_from_events(simple)
    check("START from idle counted, HOLD is not, 4 s idle",
          r["false_triggers"] == 2 and r["per_gesture"]["point"] == 1
          and r["per_gesture"]["pinch"] == 1 and r["missed_triggers"] == 0
          and abs(r["idle_seconds"] - 4.0) < 1e-9
          and abs(r["rate_per_minute"] - 2.0 / (4.0 / 60.0)) < 1e-9, f"({r})")

    noisy = [
        ev(EventType.START, Gesture.POINT, 0.0),
        ev(EventType.END, Gesture.POINT, 1.0),
        ev(EventType.START, Gesture.PINCH, 6.0),       # false trigger (idle -> pinch)
        ev(EventType.END, Gesture.PINCH, 6.4),
        ev(EventType.TRIGGER, Gesture.SWIPE_LEFT, 10.0, Hand.LEFT),  # false trigger (swipe while idle)
        ev(EventType.HOLD, Gesture.FIST, 11.0),        # START was missed
        ev(EventType.END, Gesture.FIST, 11.5),
    ]
    c = FalseTriggerCounter().feed_events(noisy)
    r = c.report()
    idle = 5.0 + 3.6 + 1.0  # 1->6 idle, 6.4->10 idle, 10->11 idle; HOLD..END is active
    check("false START + false TRIGGER counted per gesture",
          r["false_triggers"] == 3 and r["per_gesture"]["pinch"] == 1
          and r["per_gesture"]["swipe_left"] == 1 and r["per_gesture"]["point"] == 1, f"({r})")
    check("idle seconds and rate per minute",
          abs(r["idle_seconds"] - idle) < 1e-9
          and abs(r["rate_per_minute"] - 3.0 / (idle / 60.0)) < 1e-9, f"({idle} s)")
    check("END without START is a missed trigger", r["missed_triggers"] == 1 and c.active is None)

    active_trigger = FalseTriggerCounter().feed_events([
        ev(EventType.START, Gesture.POINT, 0.0),
        ev(EventType.TRIGGER, Gesture.SWIPE_LEFT, 0.5, Hand.LEFT),  # while POINT is active
        ev(EventType.END, Gesture.POINT, 1.0),
    ])
    check("TRIGGER during an active gesture is not a false trigger",
          active_trigger.false_triggers == 1
          and active_trigger.per_gesture["swipe_left"] == 0, f"({active_trigger.report()})")

    bad = [
        ev(EventType.START, Gesture.POINT, 5.0),
        ev(EventType.END, Gesture.POINT, 4.0),         # backwards clock
        SimpleNamespace(timestamp=float("nan"), gesture=Gesture.POINT, type=EventType.START),
        SimpleNamespace(timestamp=float("inf"), gesture=Gesture.POINT, type=EventType.START),
        ev(EventType.END, Gesture.POINT, 6.0),
        ev(EventType.START, Gesture.PINCH, 9.0),       # both STARTs are false triggers
    ]
    r_bad = count_from_events(bad)
    check("out-of-order and non-finite timestamps ignored safely",
          r_bad["ignored_events"] == 3 and r_bad["false_triggers"] == 2
          and abs(r_bad["idle_seconds"] - 3.0) < 1e-9, f"({r_bad})")
    check("no idle time -> rate is None", FalseTriggerCounter().rate_per_minute() is None)

    restricted = FalseTriggerCounter(active_gestures={Gesture.POINT})
    restricted.feed_events([
        ev(EventType.START, Gesture.POINT, 0.0),      # false trigger
        ev(EventType.END, Gesture.POINT, 2.0),
        ev(EventType.START, Gesture.PINCH, 4.0),      # not an active gesture in this config
        ev(EventType.END, Gesture.PINCH, 5.0),
        ev(EventType.START, Gesture.IDLE, 6.0),       # idle never triggers
    ])
    check("active_gestures and idle_gesture are respected",
          restricted.false_triggers == 1 and restricted.per_gesture["point"] == 1
          and set(restricted.per_gesture) == {"point"}
          and abs(restricted.idle_seconds - 4.0) < 1e-9, f"({restricted.report()})")
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
