"""Gesture-driven transforms for the selected scene objects.

Turns hand landmark motion into undoable `TransformObject` commands:

  MOVE    one-hand PINCH drag: the pinch point (midpoint of thumb and index
          tips) drags the selection in the view plane (image x -> +X, image
          up -> +Y in world space).
  ROTATE  one-hand FIST drag (wrist): horizontal drag yaws around Y, vertical
          drag pitches around X. With both hands in a fist the roll around Z
          follows the angle of the line between the two wrists as well.
  SCALE   two-hand PINCH: the distance between the two pinch points scales the
          selection uniformly, and the midpoint between the hands moves it.

The scene is NOT mutated while dragging. `preview()` returns the candidate
transforms (used by the renderer for live feedback) and `finish()` commits one
`TransformObject` per changed object onto the `CommandStack`, so a whole drag
is a single undo step. `SWIPE_LEFT` cancels an interaction in progress.

Landmarks are (21, 2+) image coordinates in 0..1 (x right, y down), the same
array produced by MediaPipe and stored in `mirage.tracking.Hand.landmarks`.

Self-test:  python -m mirage.editor.transform
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from mirage.gesture.events import EventType, Gesture, GestureEvent, Hand as Side

from .commands import CommandStack, TransformObject
from .scene import Scene
from .selection import Selection
from .snapping import snap_position, snap_rotation, snap_scale

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
_EPS = 1e-9


class TransformMode(str, Enum):
    MOVE = "move"
    ROTATE = "rotate"
    SCALE = "scale"


@dataclass
class TransformPreview:
    """Candidate position/rotation/scale for one object while dragging."""

    position: np.ndarray
    rotation: np.ndarray
    scale: np.ndarray


def _as_landmarks(landmarks: object) -> Optional[np.ndarray]:
    """Return a validated (21, 2) float64 view of x/y, or None."""
    try:
        arr = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] != 21 or arr.shape[1] < 2:
        return None
    xy = arr[:, :2]
    if not np.all(np.isfinite(xy)):
        return None
    return xy


def _as_side(hand: object) -> Side:
    if isinstance(hand, Side):
        if hand is Side.BOTH:
            raise ValueError("transform landmarks are per hand (LEFT or RIGHT)")
        return hand
    text = str(hand).strip().lower()
    if text in ("left", "l"):
        return Side.LEFT
    if text in ("right", "r"):
        return Side.RIGHT
    raise ValueError(f"hand must be LEFT or RIGHT, got {hand!r}")


def _other_side(hand: Side) -> Side:
    return Side.LEFT if hand is Side.RIGHT else Side.RIGHT


def _clean_landmarks(landmarks: Optional[Mapping[object, object]]) -> Dict[Side, np.ndarray]:
    out: Dict[Side, np.ndarray] = {}
    if not landmarks:
        return out
    for key, value in landmarks.items():
        try:
            side = _as_side(key)
        except ValueError:
            continue
        xy = _as_landmarks(value)
        if xy is not None:
            out[side] = xy
    return out


def wrist_point(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Wrist (landmark 0) in image x/y coordinates."""
    xy = _as_landmarks(landmarks)
    if xy is None:
        raise ValueError("landmarks must be a finite (21, 2+) array")
    return xy[WRIST].copy()


def pinch_point(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Midpoint of thumb tip (4) and index tip (8) in image x/y coordinates."""
    xy = _as_landmarks(landmarks)
    if xy is None:
        raise ValueError("landmarks must be a finite (21, 2+) array")
    return 0.5 * (xy[THUMB_TIP] + xy[INDEX_TIP])


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class GestureTransformController:
    """Convert live hand drags into undoable transforms of the selection."""

    def __init__(
        self,
        scene: Scene,
        selection: Selection,
        stack: Optional[CommandStack] = None,
        *,
        snap: bool = True,
        snap_step: float = 0.25,
        rotation_degrees: float = 15.0,
        scale_step: float = 0.25,
        move_sensitivity: float = 4.0,
        rotate_sensitivity: float = 2.5,
        min_scale: float = 0.05,
    ) -> None:
        for name, value in (
            ("snap_step", snap_step),
            ("rotation_degrees", rotation_degrees),
            ("scale_step", scale_step),
            ("move_sensitivity", move_sensitivity),
            ("rotate_sensitivity", rotate_sensitivity),
            ("min_scale", min_scale),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        self.scene = scene
        self.selection = selection
        self.stack = stack
        self.snap = bool(snap)
        self.snap_step = float(snap_step)
        self.rotation_degrees = float(rotation_degrees)
        self.scale_step = float(scale_step)
        self.move_sensitivity = float(move_sensitivity)
        self.rotate_sensitivity = float(rotate_sensitivity)
        self.min_scale = float(min_scale)

        self._active = False
        self._mode: Optional[TransformMode] = None
        self._gesture: Optional[Gesture] = None
        self._hands: List[Side] = []
        self._before: Dict[str, TransformPreview] = {}
        self._preview: Dict[str, TransformPreview] = {}
        self._anchor: Optional[np.ndarray] = None          # single-hand start point
        self._pair_dist: Optional[float] = None            # two-hand start distance
        self._pair_angle: Optional[float] = None           # two-hand start angle

    # ---- read-only state ------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active

    @property
    def mode(self) -> Optional[TransformMode]:
        return self._mode

    @property
    def gesture(self) -> Optional[Gesture]:
        return self._gesture

    @property
    def hands(self) -> Tuple[Side, ...]:
        return tuple(self._hands)

    @property
    def object_ids(self) -> Tuple[str, ...]:
        return tuple(self._before)

    def preview(self) -> Dict[str, TransformPreview]:
        """Candidate transforms keyed by object id (empty when idle)."""
        return {
            oid: TransformPreview(p.position.copy(), p.rotation.copy(), p.scale.copy())
            for oid, p in self._preview.items()
        }

    # ---- interaction ----------------------------------------------------------
    def begin(
        self,
        mode: Union[TransformMode, str],
        landmarks: Optional[Mapping[object, object]],
        hand: Optional[Union[Side, str]] = None,
        *,
        gesture: Optional[Gesture] = None,
    ) -> bool:
        """Start a drag on the current selection. Returns False if nothing can start."""
        try:
            mode = TransformMode(mode)
        except ValueError as exc:
            raise ValueError(f"unknown transform mode {mode!r}") from exc
        self.cancel()
        self.selection.prune(self.scene)
        # stable scene order
        ids = [obj.id for obj in self.scene.objects() if obj.id in self.selection.ids]
        if not ids:
            return False
        lms = _clean_landmarks(landmarks)
        if not lms:
            return False

        chosen: List[Side] = []
        if hand is not None:
            primary = _as_side(hand)
            if primary not in lms:
                return False
        else:
            primary = next(iter(lms))
        chosen = [primary]
        if mode is TransformMode.SCALE:
            other = _other_side(primary)
            if other not in lms:
                return False
            chosen.append(other)

        anchor: Optional[np.ndarray] = None
        pair_dist: Optional[float] = None
        pair_angle: Optional[float] = None
        if mode is TransformMode.MOVE:
            anchor = pinch_point(lms[primary])
        elif mode is TransformMode.ROTATE:
            anchor = wrist_point(lms[primary])
            other = _other_side(primary)
            if other in lms:
                other_anchor = wrist_point(lms[other])
                chosen.append(other)
                pair_angle = math.atan2(other_anchor[1] - anchor[1], other_anchor[0] - anchor[0])
        elif mode is TransformMode.SCALE:
            p1 = pinch_point(lms[chosen[0]])
            p2 = pinch_point(lms[chosen[1]])
            pair_dist = float(np.linalg.norm(p2 - p1))
            if pair_dist < _EPS:
                return False
            anchor = 0.5 * (p1 + p2)
            pair_angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])

        before: Dict[str, TransformPreview] = {}
        for oid in ids:
            obj = self.scene.get(oid)
            if obj is None:
                continue
            before[oid] = TransformPreview(obj.position.copy(), obj.rotation.copy(), obj.scale.copy())
        if not before:
            return False

        self._active = True
        self._mode = mode
        self._gesture = gesture
        self._hands = chosen
        self._before = before
        self._preview = {
            oid: TransformPreview(p.position.copy(), p.rotation.copy(), p.scale.copy())
            for oid, p in before.items()
        }
        self._anchor = anchor
        self._pair_dist = pair_dist
        self._pair_angle = pair_angle
        return True

    def update(self, landmarks: Optional[Mapping[object, object]]) -> bool:
        """Recompute the preview from the current landmarks. Returns True if updated."""
        if not self._active or self._mode is None or self._anchor is None:
            return False
        lms = _clean_landmarks(landmarks)
        if any(side not in lms for side in self._hands):
            return False

        mode = self._mode
        delta_pos = np.zeros(3, dtype=np.float64)
        delta_rot = np.zeros(3, dtype=np.float64)
        factor = 1.0

        if mode is TransformMode.MOVE:
            cur = pinch_point(lms[self._hands[0]])
            d = cur - self._anchor
            delta_pos = np.array([
                d[0] * self.move_sensitivity,
                -d[1] * self.move_sensitivity,
                0.0,
            ])
        elif mode is TransformMode.ROTATE:
            cur = wrist_point(lms[self._hands[0]])
            d = cur - self._anchor
            roll = 0.0
            if len(self._hands) == 2 and self._pair_angle is not None:
                other = wrist_point(lms[self._hands[1]])
                angle = math.atan2(other[1] - cur[1], other[0] - cur[0])
                roll = _wrap_angle(angle - self._pair_angle)
            delta_rot = np.array([
                -d[1] * self.rotate_sensitivity,
                d[0] * self.rotate_sensitivity,
                roll,
            ])
        elif mode is TransformMode.SCALE:
            p1 = pinch_point(lms[self._hands[0]])
            p2 = pinch_point(lms[self._hands[1]])
            dist = float(np.linalg.norm(p2 - p1))
            if self._pair_dist is None or self._pair_dist < _EPS:
                return False
            factor = max(dist / self._pair_dist, _EPS)
            mid = 0.5 * (p1 + p2)
            d = mid - self._anchor
            delta_pos = np.array([
                d[0] * self.move_sensitivity,
                -d[1] * self.move_sensitivity,
                0.0,
            ])

        preview: Dict[str, TransformPreview] = {}
        for oid, before in self._before.items():
            pos = before.position + delta_pos
            rot = before.rotation + delta_rot
            scale = np.maximum(before.scale * factor, self.min_scale)
            if self.snap:
                if mode is TransformMode.MOVE:
                    pos = snap_position(pos, self.snap_step, True)
                elif mode is TransformMode.ROTATE:
                    rot = snap_rotation(rot, self.rotation_degrees, True)
                else:
                    pos = snap_position(pos, self.snap_step, True)
                    scale = np.maximum(snap_scale(scale, self.scale_step, True), self.min_scale)
            preview[oid] = TransformPreview(
                np.asarray(pos, dtype=np.float64),
                np.asarray(rot, dtype=np.float64),
                np.asarray(scale, dtype=np.float64),
            )
        self._preview = preview
        return True

    def handle_events(
        self,
        events: Sequence[GestureEvent],
        landmarks: Optional[Mapping[object, object]],
        active_gestures: Optional[Mapping[object, Optional[Gesture]]] = None,
    ) -> List[str]:
        """Feed gesture events and landmarks (one frame). Returns action labels.

        Action labels are `'move'`, `'rotate'`, `'scale'`, `'commit:<id>'` and
        `'cancel'`. Ignored events produce no label.
        """
        actions: List[str] = []
        active_map: Dict[Side, Optional[Gesture]] = {}
        if active_gestures:
            for key, value in active_gestures.items():
                try:
                    active_map[_as_side(key)] = value
                except ValueError:
                    continue

        for event in events:
            if not isinstance(event, GestureEvent):
                continue
            if event.type is EventType.TRIGGER and event.gesture is Gesture.SWIPE_LEFT:
                if self._active and self.cancel():
                    actions.append("cancel")
                continue
            if event.hand is Side.BOTH:
                continue
            if event.type is EventType.START:
                if self._active:
                    actions.extend(self._commit_labels())
                mode = self._mode_for(event.gesture, event.hand, landmarks, active_map)
                if mode is None:
                    continue
                if self.begin(mode, landmarks, event.hand, gesture=event.gesture):
                    actions.append(mode.value)
                    self.update(landmarks)
            elif event.type is EventType.END:
                if self._active and (self._gesture is event.gesture or self._gesture is None):
                    actions.extend(self._commit_labels())
        if self._active:
            self.update(landmarks)
        return actions

    def finish(self) -> List[str]:
        """Commit the preview onto the scene/stack. Returns committed labels."""
        return self._commit_labels()

    def cancel(self) -> bool:
        """Drop an interaction without touching the scene. True if one was active."""
        was_active = self._active
        self._active = False
        self._mode = None
        self._gesture = None
        self._hands = []
        self._before = {}
        self._preview = {}
        self._anchor = None
        self._pair_dist = None
        self._pair_angle = None
        return was_active

    # ---- internals ------------------------------------------------------------
    def _mode_for(
        self,
        gesture: Gesture,
        hand: Side,
        landmarks: Optional[Mapping[object, object]],
        active_map: Mapping[Side, Optional[Gesture]],
    ) -> Optional[TransformMode]:
        if gesture is Gesture.PINCH:
            other = _other_side(hand)
            both_pinch = active_map.get(other) is Gesture.PINCH and bool(_clean_landmarks(landmarks))
            return TransformMode.SCALE if both_pinch else TransformMode.MOVE
        if gesture is Gesture.FIST:
            return TransformMode.ROTATE
        return None

    def _commit_labels(self) -> List[str]:
        if not self._active:
            return []
        labels: List[str] = []
        for oid, before in self._before.items():
            candidate = self._preview.get(oid)
            if candidate is None:
                continue
            if (
                np.allclose(before.position, candidate.position, atol=1e-9)
                and np.allclose(before.rotation, candidate.rotation, atol=1e-9)
                and np.allclose(before.scale, candidate.scale, atol=1e-9)
            ):
                continue
            obj = self.scene.get(oid)
            if obj is None:
                continue
            if self.stack is not None:
                cmd = TransformObject(
                    oid,
                    scene=self.scene,
                    position=candidate.position,
                    rotation=candidate.rotation,
                    scale=candidate.scale,
                )
                self.stack.do(cmd, self.scene)
            else:
                obj.position = candidate.position.copy()
                obj.rotation = candidate.rotation.copy()
                obj.scale = candidate.scale.copy()
            labels.append(f"commit:{oid}")
        self.cancel()
        return labels


# ---- self-test ----------------------------------------------------------------
def _fake_landmarks(pinch_xy: Tuple[float, float], wrist_xy: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """21x3 landmark array with chosen thumb/index-tip midpoint and wrist."""
    xy = np.zeros((21, 3), dtype=np.float64)
    px, py = pinch_xy
    xy[THUMB_TIP] = (px + 0.01, py - 0.01, 0.0)
    xy[INDEX_TIP] = (px - 0.01, py + 0.01, 0.0)
    if wrist_xy is None:
        wrist_xy = (px, py + 0.15)
    xy[WRIST] = (wrist_xy[0], wrist_xy[1], 0.0)
    return xy


def _synthetic_checks() -> bool:
    from .scene import make_primitive

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    def fresh():
        scene = Scene()
        box = make_primitive("box", size=1.0, object_id="box1")
        scene.add(box)
        sel = Selection()
        sel.select(["box1"])
        stack = CommandStack()
        ctl = GestureTransformController(scene, sel, stack, snap=False, move_sensitivity=4.0,
                                         rotate_sensitivity=2.5)
        return scene, sel, stack, ctl

    # MOVE single-hand pinch
    scene, sel, stack, ctl = fresh()
    start = {"Right": _fake_landmarks((0.50, 0.50))}
    moved = {"Right": _fake_landmarks((0.60, 0.45))}
    ok_begin = ctl.begin(TransformMode.MOVE, start, Side.RIGHT)
    ok_update = ctl.update(moved)
    pv = ctl.preview()["box1"]
    check("move: begin/update", ok_begin and ok_update and ctl.active and ctl.mode is TransformMode.MOVE)
    check("move: preview delta x=+0.4 y=+0.2 (image y up)",
          np.allclose(pv.position, [0.4, 0.2, 0.0], atol=1e-9), str(pv.position))
    check("scene untouched during drag", np.allclose(scene.get("box1").position, 0.0))
    labels = ctl.finish()
    check("move: finish commits one command", labels == ["commit:box1"] and len(stack.history) == 1
          and allclose(scene.get("box1").position, [0.4, 0.2, 0.0]))
    stack.undo(scene)
    check("move: undo restores", allclose(scene.get("box1").position, 0.0)
          and stack.redo(scene) == "box1" and allclose(scene.get("box1").position, [0.4, 0.2, 0.0]))

    # snapping
    scene, sel, stack, _ = fresh()
    snap_ctl = GestureTransformController(scene, sel, stack, snap=True, snap_step=0.25, rotation_degrees=15.0)
    snap_ctl.begin(TransformMode.MOVE, start, Side.RIGHT)
    snap_ctl.update(moved)
    check("move: snapping to 0.25 grid", np.allclose(snap_ctl.preview()["box1"].position, [0.5, 0.25, 0.0]))
    snap_ctl.finish()

    # ROTATE single-hand fist
    scene, sel, stack, ctl = fresh()
    f0 = {"Right": _fake_landmarks((0.5, 0.5), wrist_xy=(0.5, 0.5))}
    f1 = {"Right": _fake_landmarks((0.5, 0.5), wrist_xy=(0.6, 0.4))}
    check("rotate: begin fist", ctl.begin(TransformMode.ROTATE, f0, Side.RIGHT))
    ctl.update(f1)
    rot = ctl.preview()["box1"].rotation
    check("rotate: pitch -dy, yaw +dx", np.allclose(rot, [0.1 * 2.5, 0.1 * 2.5, 0.0], atol=1e-9), str(rot))
    ctl.finish()
    check("rotate: committed", allclose(scene.get("box1").rotation, [0.25, 0.25, 0.0]))
    stack.undo(scene)
    check("rotate: undo restores", allclose(scene.get("box1").rotation, 0.0))

    scene, sel, stack, _ = fresh()
    snap_ctl = GestureTransformController(scene, sel, stack, snap=True, rotation_degrees=15.0)
    snap_ctl.begin(TransformMode.ROTATE, f0, Side.RIGHT)
    snap_ctl.update(f1)
    check("rotate: snapping to 15 deg", allclose(snap_ctl.preview()["box1"].rotation,
                                                 [math.radians(15.0), math.radians(15.0), 0.0]))
    snap_ctl.cancel()

    # SCALE two-hand pinch
    scene, sel, stack, ctl = fresh()
    s0 = {"Left": _fake_landmarks((0.4, 0.5)), "Right": _fake_landmarks((0.6, 0.5))}
    s1 = {"Left": _fake_landmarks((0.35, 0.5)), "Right": _fake_landmarks((0.65, 0.5))}
    check("scale: begin two hands", ctl.begin(TransformMode.SCALE, s0, Side.LEFT))
    ctl.update(s1)
    pv = ctl.preview()["box1"]
    check("scale: factor 1.5 and midpoint stays", np.allclose(pv.scale, 1.5) and np.allclose(pv.position, 0.0),
          f"scale={pv.scale} pos={pv.position}")
    ctl.finish()
    check("scale: committed", allclose(scene.get("box1").scale, 1.5))
    stack.undo(scene)
    check("scale: undo restores", allclose(scene.get("box1").scale, 1.0))

    # SCALE needs both hands
    scene, sel, stack, ctl = fresh()
    check("scale: rejects missing second hand", not ctl.begin(TransformMode.SCALE, start, Side.RIGHT))

    # two-hand rotate adds roll from line angle
    scene, sel, stack, ctl = fresh()
    r0 = {"Left": _fake_landmarks((0.5, 0.5), wrist_xy=(0.4, 0.5)),
          "Right": _fake_landmarks((0.5, 0.5), wrist_xy=(0.6, 0.5))}
    r1 = {"Left": _fake_landmarks((0.5, 0.5), wrist_xy=(0.4, 0.54)),
          "Right": _fake_landmarks((0.5, 0.5), wrist_xy=(0.6, 0.46))}
    check("rotate: both wrists tracked", ctl.begin(TransformMode.ROTATE, r0, Side.LEFT))
    ctl.update(r1)
    roll = ctl.preview()["box1"].rotation[2]
    check("rotate: two-hand roll follows line angle", abs(roll) > 0.05, f"roll={roll:.3f}")
    ctl.cancel()

    # events: PINCH START -> drag -> PINCH END commits; SWIPE cancels
    scene, sel, stack, ctl = fresh()
    ev = [
        GestureEvent(EventType.START, Gesture.PINCH, Side.RIGHT, timestamp=1.0),
    ]
    acts = ctl.handle_events(ev, start, {Side.RIGHT: Gesture.PINCH})
    check("events: pinch start -> move", acts == ["move"] and ctl.mode is TransformMode.MOVE)
    acts = ctl.handle_events([], moved)
    check("events: drag updates preview", np.allclose(ctl.preview()["box1"].position, [0.4, 0.2, 0.0]))
    end_ev = [GestureEvent(EventType.END, Gesture.PINCH, Side.RIGHT, timestamp=1.2)]
    acts = ctl.handle_events(end_ev, moved)
    check("events: pinch end commits", acts == ["commit:box1"] and not ctl.active
          and allclose(scene.get("box1").position, [0.4, 0.2, 0.0]))

    scene, sel, stack, ctl = fresh()
    ctl.handle_events(ev, start, {Side.RIGHT: Gesture.PINCH})
    ctl.handle_events([], moved)
    swipe = [GestureEvent(EventType.TRIGGER, Gesture.SWIPE_LEFT, Side.RIGHT, timestamp=1.1)]
    acts = ctl.handle_events(swipe, moved)
    check("events: swipe cancels without committing", acts == ["cancel"] and not ctl.active
          and len(stack.history) == 0 and allclose(scene.get("box1").position, 0.0))

    # events: both hands pinching -> SCALE
    scene, sel, stack, ctl = fresh()
    acts = ctl.handle_events(ev, s0, {Side.LEFT: Gesture.PINCH, Side.RIGHT: Gesture.PINCH})
    check("events: both hands pinching starts SCALE", acts == ["scale"] and ctl.mode is TransformMode.SCALE)
    ctl.handle_events([], s1)
    ctl.finish()
    check("events: two-hand scale commits", allclose(scene.get("box1").scale, 1.5))

    # empty selection and bad inputs
    scene = Scene()
    sel = Selection()
    ctl = GestureTransformController(scene, sel, CommandStack(), snap=False)
    check("empty selection does nothing", not ctl.begin(TransformMode.MOVE, start, Side.RIGHT) and not ctl.active)
    scene2 = Scene()
    scene2.add(make_primitive("box", 1.0, object_id="b"))
    sel2 = Selection()
    sel2.select(["b"])
    ctl2 = GestureTransformController(scene2, sel2, CommandStack())
    ctl2.begin(TransformMode.MOVE, start, Side.RIGHT)
    check("NaN landmarks ignored (preview unchanged)", not ctl2.update({"Right": np.full((21, 3), np.nan)}))
    bad = {"Right": _fake_landmarks((0.5, 0.5))}
    bad["Right"][3, 0] = np.nan
    check("invalid landmark frame ignored", not ctl2.update(bad))
    ctl2.cancel()
    for kwargs in ({"snap_step": 0}, {"rotation_degrees": -1}, {"min_scale": 0}, {"move_sensitivity": float("inf")}):
        try:
            GestureTransformController(scene2, sel2, **kwargs)
            check(f"rejects {kwargs}", False)
        except ValueError:
            check(f"rejects {kwargs}", True)
    try:
        ctl2.begin("rotate", {"Right": np.zeros((21, 3))}, "Both")
        check("rejects BOTH hand", False)
    except ValueError:
        check("rejects BOTH hand", True)

    # finish applies directly without a stack
    scene3 = Scene()
    scene3.add(make_primitive("box", 1.0, object_id="solo"))
    sel3 = Selection()
    sel3.select(["solo"])
    ctl3 = GestureTransformController(scene3, sel3, None, snap=False)
    ctl3.begin(TransformMode.MOVE, start, Side.RIGHT)
    ctl3.update(moved)
    labels = ctl3.finish()
    check("no stack: applies directly", labels == ["commit:solo"] and allclose(scene3.get("solo").position, [0.4, 0.2, 0.0]))

    return all(results)


def allclose(a: object, b: object) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=1e-6))


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
