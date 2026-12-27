"""Tests for gesture events, state machine and swipe detection."""
from __future__ import annotations

import pytest

from mirage.gesture.events import (
    MODEL_CLASSES,
    EventType,
    Gesture,
    GestureEvent,
    Hand,
    class_index,
    gesture_from_index,
)
from mirage.gesture.state_machine import GestureStateMachine
from mirage.gesture.swipe import SwipeDetector


def probs(gesture: Gesture, conf: float = 0.9) -> list[float]:
    p = [(1.0 - conf) / (len(MODEL_CLASSES) - 1)] * len(MODEL_CLASSES)
    p[class_index(gesture)] = conf
    return p


def test_class_index_round_trip() -> None:
    assert len(MODEL_CLASSES) == 5
    for i, g in enumerate(MODEL_CLASSES):
        assert class_index(g) == i and gesture_from_index(i) is g
    with pytest.raises(ValueError):
        class_index(Gesture.SWIPE_LEFT)
    with pytest.raises(IndexError):
        gesture_from_index(5)


def test_event_invariants() -> None:
    ev = GestureEvent(type=EventType.START, gesture=Gesture.POINT, hand=Hand.RIGHT, timestamp=1.0)
    assert ev.is_active
    with pytest.raises(ValueError):
        GestureEvent(type=EventType.TRIGGER, gesture=Gesture.POINT, hand=Hand.RIGHT, timestamp=1.0)
    with pytest.raises(ValueError):
        GestureEvent(type=EventType.HOLD, gesture=Gesture.SWIPE_LEFT, hand=Hand.RIGHT, timestamp=1.0)
    with pytest.raises(ValueError):
        GestureEvent(type=EventType.HOLD, gesture=Gesture.TWO_PINCH, hand=Hand.RIGHT, timestamp=1.0)


def test_entry_debounce_hold_and_exit_hysteresis() -> None:
    sm = GestureStateMachine(Hand.RIGHT, enter_time_s=0.1, exit_time_s=0.1)
    assert sm.update(0.0, probs(Gesture.POINT)) == []           # candidate starts
    events = sm.update(0.05, probs(Gesture.POINT))
    assert events == []                                          # not held long enough
    events = sm.update(0.10, probs(Gesture.POINT))
    assert [e.type for e in events] == [EventType.START]
    assert sm.active is Gesture.POINT
    events = sm.update(0.15, probs(Gesture.IDLE, 0.8))
    assert [e.type for e in events] == [EventType.HOLD]           # grace period
    events = sm.update(0.26, probs(Gesture.IDLE, 0.8))
    assert [e.type for e in events] == [EventType.END]
    assert sm.active is None


def test_reset_and_gap_close_active() -> None:
    sm = GestureStateMachine(Hand.LEFT, max_gap_s=0.5)
    sm.update(0.0, probs(Gesture.FIST))
    sm.update(0.15, probs(Gesture.FIST))
    assert sm.active is Gesture.FIST
    events = sm.reset(1.0)
    assert [e.type for e in events] == [EventType.END]
    assert sm.active is None


def test_rejects_invalid_probabilities() -> None:
    sm = GestureStateMachine(Hand.RIGHT)
    with pytest.raises(ValueError):
        sm.update(0.0, [0.5] * 3)
    assert sm.update(0.0, [float("nan")] * 5) == []
    with pytest.raises(ValueError):
        GestureStateMachine(Hand.BOTH)


def test_swipe_left_fires_once_then_cooldown() -> None:
    sw = SwipeDetector(Hand.RIGHT, min_distance=0.2, min_speed=0.8, cooldown_s=0.5)
    assert sw.update(0.00, 0.9, 0.5) is None
    assert sw.update(0.05, 0.7, 0.5) is None
    ev = sw.update(0.15, 0.4, 0.51)
    assert ev is not None and ev.gesture is Gesture.SWIPE_LEFT and ev.type is EventType.TRIGGER
    assert sw.update(0.20, 0.2, 0.5) is None                    # cooldown


def test_swipe_requires_open_hand_and_horizontal_motion() -> None:
    sw = SwipeDetector(Hand.RIGHT)
    assert sw.update(0.0, 0.9, 0.5, is_open=False) is None
    assert sw.update(0.05, 0.5, 0.5, is_open=False) is None
    assert sw.update(0.15, 0.2, 0.5) is None                    # history was cleared
    sw2 = SwipeDetector(Hand.LEFT)
    assert sw2.update(0.0, 0.9, 0.1) is None
    assert sw2.update(0.15, 0.5, 0.9) is None                   # too much vertical drift
