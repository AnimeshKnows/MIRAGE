"""Live pipeline: tracked hands -> gestures -> console editor actions + preview.

`LiveSession` is the glue of the running application. One call to `update()`
takes the tracked hands of a camera frame and:

  1. smooths landmarks (One Euro) and normalizes world landmarks to 63 floats
  2. predicts 5-class probabilities (rule model by default, or any GestureModel)
  3. runs one debounced state machine per hand plus a swipe detector
  4. applies the resulting events to the editor:
       PINCH drag             -> move selection (GestureTransformController)
       FIST drag              -> rotate selection
       both hands PINCH       -> scale selection
       POINT held + moving    -> air-draw a stroke; release extrudes/tubes it
       open PALM              -> deselect
       SWIPE_LEFT (open hand) -> undo last command (cancels an active drag/stroke)
  5. records false-trigger events and per-frame latency

`render()` draws the holographic scene overlay + HUD on the camera frame, and
`run_live()` is the full camera -> MediaPipe -> session -> OpenCV window loop
used by `python -m mirage live`.

Self-test:  python -m mirage.live
"""
from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from mirage.config import RuntimeConfig
from mirage.draw.geometry import stroke_to_mesh
from mirage.draw.simplify import simplify_stroke
from mirage.draw.stroke import StrokeCapture
from mirage.editor.commands import AddObject, CommandStack
from mirage.editor.scene import Object3D, Scene
from mirage.editor.selection import Selection
from mirage.editor.transform import GestureTransformController
from mirage.eval.false_triggers import FalseTriggerCounter
from mirage.eval.latency import LatencyTracker
from mirage.gesture.events import (
    NUM_MODEL_CLASSES,
    EventType,
    Gesture,
    GestureEvent,
    Hand as Side,
    class_index,
)
from mirage.gesture.model import RuleBasedGestureModel
from mirage.gesture.state_machine import GestureStateMachine
from mirage.gesture.swipe import SwipeDetector
from mirage.render import HoloRenderer
from mirage.tracking.normalize import FEATURE_DIM, normalize_landmarks
from mirage.tracking.one_euro import HandSmoother

WRIST = 0
INDEX_TIP = 8


def _idle_probs() -> np.ndarray:
    p = np.zeros(NUM_MODEL_CLASSES, dtype=np.float64)
    p[class_index(Gesture.IDLE)] = 1.0
    return p


def _side_of(label: object) -> Optional[Side]:
    if isinstance(label, Side):
        return label if label is not Side.BOTH else None
    text = str(label).strip().lower()
    if text == "left":
        return Side.LEFT
    if text == "right":
        return Side.RIGHT
    return None


class LiveSession:
    """Frame-by-frame gesture recognition and editor control (no camera here)."""

    def __init__(
        self,
        scene: Optional[Scene] = None,
        selection: Optional[Selection] = None,
        stack: Optional[CommandStack] = None,
        *,
        model: Optional[Any] = None,
        config: Optional[RuntimeConfig] = None,
        smoother: Optional[Any] = None,
        transform: Optional[GestureTransformController] = None,
        renderer: Optional[HoloRenderer] = None,
        draw: bool = True,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.scene = scene if scene is not None else Scene()
        self.selection = selection if selection is not None else Selection()
        self.stack = stack if stack is not None else CommandStack()
        self.model = model if model is not None else RuleBasedGestureModel()

        sm = self.config.smoothing
        self.smoother = smoother or HandSmoother(
            min_cutoff=sm.min_cutoff,
            beta=sm.beta,
            world_beta=sm.world_beta,
            d_cutoff=sm.d_cutoff,
            max_gap_ms=sm.max_gap_ms,
        )
        g = self.config.gesture
        self.machines: Dict[Side, GestureStateMachine] = {
            side: GestureStateMachine(
                side,
                enter_threshold=g.enter_threshold,
                exit_threshold=g.exit_threshold,
                enter_time_s=g.enter_time_s,
                exit_time_s=g.exit_time_s,
                max_gap_s=g.max_gap_s,
            )
            for side in (Side.LEFT, Side.RIGHT)
        }
        sw = self.config.swipe
        self.swipes: Dict[Side, SwipeDetector] = {
            side: SwipeDetector(
                side,
                window_s=sw.window_s,
                min_distance=sw.min_distance,
                min_speed=sw.min_speed,
                max_vertical_ratio=sw.max_vertical_ratio,
                cooldown_s=sw.cooldown_s,
                min_samples=sw.min_samples,
            )
            for side in (Side.LEFT, Side.RIGHT)
        }
        sn = self.config.snapping
        self.transform = transform or GestureTransformController(
            self.scene,
            self.selection,
            self.stack,
            snap=sn.enabled,
            snap_step=sn.step,
            rotation_degrees=sn.rotation_degrees,
        )
        self.renderer = renderer or HoloRenderer()
        self.false_triggers = FalseTriggerCounter()
        self.latency = LatencyTracker()

        self.draw_enabled = bool(draw)
        self.default_extrude_depth = float(self.config.editor.default_extrude_depth)
        self.default_color = tuple(self.config.editor.default_color)
        self._drawing: Optional[Dict[str, Any]] = None
        self._draw_counter = 0

        self.frames = 0
        self.last_timestamp_ms: Optional[int] = None
        self.last_events: List[GestureEvent] = []
        self.last_actions: List[str] = []
        self.last_hands: Dict[Side, np.ndarray] = {}
        self.last_probs: Dict[Side, np.ndarray] = {}

    # ---- read-only views ------------------------------------------------------
    @property
    def drawing(self) -> bool:
        return self._drawing is not None

    def active_gestures(self) -> Dict[Side, Optional[Gesture]]:
        return {side: self.machines[side].active for side in (Side.LEFT, Side.RIGHT)}

    def gesture_label(self) -> str:
        parts = []
        for side, short in ((Side.LEFT, "L"), (Side.RIGHT, "R")):
            g = self.machines[side].active
            if g is not None:
                parts.append(f"{short}:{g.value}")
        if self.transform.active and self.transform.mode is not None:
            parts.append(self.transform.mode.value)
        return " ".join(parts) if parts else "idle"

    # ---- frame processing -----------------------------------------------------
    def update(self, timestamp_ms: int, hands: Sequence[Any]) -> List[GestureEvent]:
        """Process tracked hands for one frame. Returns this frame's gesture events."""
        t_start = time.perf_counter()
        ts_ms = int(timestamp_ms)
        self.last_timestamp_ms = ts_ms
        t = ts_ms / 1000.0

        smoothed = list(self.smoother.update(list(hands), ts_ms)) if hands else []
        by_side: Dict[Side, Any] = {}
        for hand in smoothed:
            side = _side_of(getattr(hand, "handedness", ""))
            if side is not None and side not in by_side:
                by_side[side] = hand

        events: List[GestureEvent] = []
        landmarks_img: Dict[Side, np.ndarray] = {}
        probs: Dict[Side, np.ndarray] = {}

        for side in (Side.LEFT, Side.RIGHT):
            hand = by_side.get(side)
            if hand is None:
                events.extend(self.machines[side].reset(t))
                self.swipes[side].reset()
                continue
            try:
                img = np.asarray(hand.landmarks, dtype=np.float64)
            except (TypeError, ValueError, AttributeError):
                img = np.zeros((0, 0))
            if img.ndim != 2 or img.shape[0] != 21 or img.shape[1] < 2 or not np.all(np.isfinite(img[:, :2])):
                events.extend(self.machines[side].reset(t))
                self.swipes[side].reset()
                continue
            landmarks_img[side] = img[:, :2].copy()

            try:
                world = np.asarray(hand.world_landmarks, dtype=np.float32)
                norm = normalize_landmarks(world, side.value.capitalize())
            except (TypeError, ValueError, AttributeError):
                norm = None
            if norm is None:
                p = _idle_probs()
            else:
                try:
                    p = np.asarray(self.model.predict(norm.reshape(FEATURE_DIM)), dtype=np.float64)
                except Exception:  # a broken custom model must not kill the session
                    p = _idle_probs()
                if p.shape != (NUM_MODEL_CLASSES,) or not np.all(np.isfinite(p)):
                    p = _idle_probs()
            probs[side] = p.astype(np.float32)

            events.extend(self.machines[side].update(t, p.tolist()))

            palm_p = float(p[class_index(Gesture.PALM)])
            is_open = palm_p >= 0.35 or self.machines[side].active is Gesture.PALM
            swipe_ev = self.swipes[side].update(
                t, float(img[WRIST, 0]), float(img[WRIST, 1]), is_open=is_open
            )
            if swipe_ev is not None:
                events.append(swipe_ev)

        self.last_hands = landmarks_img
        self.last_probs = probs
        self.last_events = events
        self.false_triggers.feed_events(events)

        actions: List[str] = []
        if self.draw_enabled:
            actions.extend(self._handle_draw_events(events, landmarks_img))
            if self._drawing is not None:
                self._add_draw_point(self._drawing["hand"], landmarks_img)

        active_map = self.active_gestures()
        actions.extend(self.transform.handle_events(events, landmarks_img, active_map))

        actions.extend(self._handle_swipe_and_palm(events))

        self.last_actions = actions
        self.frames += 1
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.latency.record_frame(t, total_ms=elapsed_ms, update=elapsed_ms)
        return events

    # ---- drawing --------------------------------------------------------------
    def _handle_draw_events(self, events: Sequence[GestureEvent], landmarks_img: Mapping[Side, np.ndarray]) -> List[str]:
        actions: List[str] = []
        for ev in events:
            if ev.hand is Side.BOTH:
                continue
            if ev.type is EventType.START and ev.gesture is Gesture.POINT:
                if self._drawing is None:
                    self._drawing = {"hand": ev.hand, "capture": StrokeCapture(min_distance=0.03)}
                    self._add_draw_point(ev.hand, landmarks_img)
                    actions.append("draw:start")
            elif ev.type is EventType.END and ev.gesture is Gesture.POINT:
                if self._drawing is not None and self._drawing["hand"] is ev.hand:
                    actions.extend(self._finish_drawing())
        return actions

    @staticmethod
    def _drawing_point(xy: np.ndarray) -> np.ndarray:
        """Image x/y (0..1, y down) -> centered drawing-plane coords (y up, +-1)."""
        return np.array([(float(xy[0]) - 0.5) * 2.0, (0.5 - float(xy[1])) * 2.0], dtype=np.float32)

    def _add_draw_point(self, side: Side, landmarks_img: Mapping[Side, np.ndarray]) -> None:
        if self._drawing is None:
            return
        pts = landmarks_img.get(side)
        if pts is None or pts.shape[0] <= INDEX_TIP:
            return
        p = self._drawing_point(pts[INDEX_TIP])
        if np.all(np.isfinite(p)):
            try:
                self._drawing["capture"].add_point(p)
            except ValueError:
                pass

    def _finish_drawing(self) -> List[str]:
        state = self._drawing
        self._drawing = None
        if state is None:
            return []
        capture: StrokeCapture = state["capture"]
        capture.close_if_near(0.2)
        stroke = capture.finish()
        if stroke.n_points < 2:
            return ["draw:discard"]
        try:
            stroke = simplify_stroke(stroke, 0.02)
            if stroke.is_closed and stroke.n_points < 3:
                return ["draw:discard"]
            mesh = stroke_to_mesh(
                stroke,
                mode="extrude",
                depth=self.default_extrude_depth,
                width=0.05,
            )
        except (ValueError, RuntimeError):
            return ["draw:discard"]
        if mesh is None or len(mesh.faces) == 0:
            return ["draw:discard"]
        self._draw_counter += 1
        obj = Object3D(
            id=self.scene.next_id("draw"),
            name=f"draw_{self._draw_counter}",
            kind="draw",
            mesh=mesh,
            color=self.default_color,
            holo=True,
            metadata={"source": "air-draw", "closed": bool(stroke.is_closed), "points": int(stroke.n_points)},
        )
        self.stack.do(AddObject(obj), self.scene)
        self.selection.select([obj.id])
        return [f"draw:{obj.id}"]

    # ---- swipe / palm ---------------------------------------------------------
    def _handle_swipe_and_palm(self, events: Sequence[GestureEvent]) -> List[str]:
        actions: List[str] = []
        for ev in events:
            if ev.type is EventType.TRIGGER and ev.gesture is Gesture.SWIPE_LEFT:
                self.transform.cancel()
                if self._drawing is not None:
                    self._drawing = None
                    actions.append("draw:discard")
                    continue
                label = self.stack.undo(self.scene)
                self.selection.prune(self.scene)
                actions.append(f"undo:{label}" if label else "undo:none")
            elif (ev.type is EventType.START and ev.gesture is Gesture.PALM
                  and ev.hand is not Side.BOTH and self.selection.ids):
                self.selection.clear()
                actions.append("deselect")
        return actions

    # ---- rendering / reporting ------------------------------------------------
    def hud_lines(self) -> List[str]:
        summary = self.latency.summary()
        fps = summary.get("fps")
        total = summary.get("total") or {}
        mean_ms = total.get("mean")
        rate = self.false_triggers.rate_per_minute()
        lines = [
            f"MIRAGE | fps {fps:4.1f}" if fps is not None else "MIRAGE | fps   -",
            f"frame {mean_ms:4.1f} ms | gesture {self.gesture_label()}",
            f"objects {len(self.scene)} | selected {len(self.selection.ids)} | undo {len(self.stack.history)}",
        ]
        if rate is not None:
            lines.append(f"activations/min {rate:4.1f}")
        return lines

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Draw the holographic overlay + HUD for the current state onto a BGR frame."""
        t0 = time.perf_counter()
        previews = self.transform.preview() if self.transform.active else None
        out = self.renderer.render(
            frame,
            self.scene,
            selection=self.selection,
            previews=previews,
            hands=self.last_hands,
            hud_lines=self.hud_lines(),
            active_gesture=None if self.gesture_label() == "idle" else self.gesture_label(),
        )
        self.latency.record("render", (time.perf_counter() - t0) * 1000.0)
        return out

    def summary(self) -> Dict[str, Any]:
        lat = self.latency.summary()
        return {
            "frames": self.frames,
            "objects": len(self.scene),
            "selected": sorted(self.selection.ids),
            "undo_depth": len(self.stack.history),
            "model": type(self.model).__name__,
            "latency": {
                "fps": lat.get("fps"),
                "total": lat.get("total"),
                "stages": lat.get("stages"),
            },
            "false_triggers": self.false_triggers.report(),
        }


# ---- full camera loop ---------------------------------------------------------
def run_live(
    *,
    config: Optional[RuntimeConfig] = None,
    preview: bool = True,
    seconds: float = 0.0,
    device: Optional[Union[int, str]] = None,
    source: Optional[Union[int, str]] = None,
    model: Optional[Any] = None,
    frames: int = 0,
    session: Optional[LiveSession] = None,
) -> int:
    """Camera -> tracker -> LiveSession -> optional holographic preview window.

    `seconds` > 0 or `frames` > 0 stop the loop automatically (0 = run until q/ESC
    or Ctrl+C). Returns 0 on a clean exit, 1 if the camera cannot be opened.
    """
    return _run_live_impl(config=config, preview=preview, seconds=seconds, device=device,
                          source=source, model=model, frames=frames, session=session)


def _run_live_impl(*, config: Optional[RuntimeConfig], preview: bool, seconds: float,
                   device: Optional[Union[int, str]], source: Optional[Union[int, str]],
                   model: Optional[Any], frames: int, session: Optional[LiveSession]) -> int:
    from mirage.console.key_input import read_key
    from mirage.render import PreviewWindow
    from mirage.tracking.camera import Camera, CameraError
    from mirage.tracking.hand_tracker import HandTracker

    cfg = config or RuntimeConfig()
    sess = session or LiveSession(config=cfg, model=model)
    window: Optional[PreviewWindow] = PreviewWindow(renderer=sess.renderer) if preview else None
    chosen_source: Union[int, str] = source if source is not None else (
        cfg.camera.device if device is None else device
    )
    cam = Camera(
        device=chosen_source,
        width=cfg.camera.width,
        height=cfg.camera.height,
        fps=cfg.camera.fps,
        mirror=cfg.camera.mirror,
    )
    t0 = time.monotonic()
    seen = 0
    key = ""
    try:
        with cam:
            with HandTracker() as tracker:
                while True:
                    frame = cam.read()
                    if frame is None:
                        continue
                    seen += 1
                    hands = tracker.process(frame)
                    sess.update(frame.timestamp_ms, hands)
                    if window is not None:
                        try:
                            window.show_image(sess.render(frame.image))
                        except Exception as exc:  # headless OpenCV builds cannot open a window
                            print(f"Preview window unavailable ({type(exc).__name__}: {exc}); continuing without it.")
                            window.close()
                            window = None
                        else:
                            if window.closed:
                                break
                    else:
                        pressed = read_key()
                        if pressed is not None and str(pressed).lower() in ("q", "\x1b"):
                            break
                    if frames > 0 and seen >= frames:
                        break
                    if seconds > 0 and time.monotonic() - t0 >= seconds:
                        break
    except CameraError as exc:
        print(f"ERROR: {exc}")
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if window is not None:
            window.close()

    summary = sess.summary()
    lat = summary["latency"]
    print(f"Live session: {summary['frames']} frames, {summary['objects']} objects, "
          f"undo depth {summary['undo_depth']}")
    if lat.get("fps") is not None:
        total = lat.get("total") or {}
        print(f"FPS {lat['fps']:.1f} | frame mean {total.get('mean', float('nan')):.1f} ms "
              f"p95 {total.get('p95', float('nan')):.1f} ms")
    ft = summary["false_triggers"]
    print(f"Activations: {ft.get('false_triggers', 0)} | rate/min "
          f"{ft.get('rate_per_minute') if ft.get('rate_per_minute') is not None else 'n/a'}")
    return 0


# ---- self-test ----------------------------------------------------------------
class _NoSmooth:
    """Identity smoother so the self-test is deterministic and fast."""

    def update(self, hands: Sequence[Any], t_ms: int) -> List[Any]:
        return list(hands)


def _fake_hand(pose: str, wrist: Tuple[float, float] = (0.5, 0.5), handedness: str = "Right",
               scale: float = 0.25) -> Any:
    from mirage.gesture.model import _synthetic_hand
    from mirage.tracking.hand_tracker import Hand as TrackedHand

    shapes = {
        "palm": ((0.0, 0.0, 0.0, 0.0), False),
        "fist": ((1.0, 1.0, 1.0, 1.0), False),
        "point": ((0.0, 1.0, 1.0, 1.0), False),
        "pinch": ((0.0, 1.0, 1.0, 1.0), True),
        "idle": ((0.5, 0.5, 0.5, 0.5), False),
    }
    curl, pinch = shapes[pose]
    norm = _synthetic_hand(curl, thumb_to_index=pinch).reshape(21, 3).astype(np.float32)
    world = norm.copy()
    if handedness == "Left":
        world[:, 0] *= -1.0
    img = np.zeros((21, 3), dtype=np.float32)
    img[:, 0] = wrist[0] + scale * norm[:, 0]
    img[:, 1] = wrist[1] - scale * norm[:, 1]
    return TrackedHand(handedness=handedness, score=0.95, landmarks=img, world_landmarks=world)


def _synthetic_checks() -> bool:
    from mirage.editor.scene import make_primitive

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    def make_session(select_box: bool = True) -> LiveSession:
        scene = Scene()
        box = make_primitive("box", size=1.0, object_id="box1")
        scene.add(box)
        sel = Selection()
        if select_box:
            sel.select(["box1"])
        cfg = RuntimeConfig()
        return LiveSession(scene, sel, CommandStack(), config=cfg, smoother=_NoSmooth())

    class Clock:
        def __init__(self, t0: float = 0.0, dt: float = 0.05):
            self.t = t0
            self.dt = dt

        def __call__(self) -> float:
            self.t += self.dt
            return self.t

    # 1. PINCH drag moves the selected box; releasing (hand lost) commits one command.
    s = make_session()
    clk = Clock(dt=0.04)
    poses = [("pinch", (0.50, 0.50))] * 8
    for x in np.linspace(0.52, 0.64, 8):
        poses.append(("pinch", (float(x), 0.50)))
    for pose, wrist in poses:
        s.update(int(clk() * 1000), [_fake_hand(pose, wrist)])
    check("pinch drag starts MOVE and previews", s.transform.active and s.transform.mode is not None
          and s.transform.mode.value == "move" and abs(float(next(iter(s.transform.preview().values())).position[0])) > 0.0)
    s.update(int(clk() * 1000), [])  # hand lost -> END -> commit
    pos = s.scene.get("box1").position
    check("hand lost commits the drag", not s.transform.active and len(s.stack.history) == 1
          and abs(float(pos[0])) > 0.0, f"pos={pos.tolist()} actions={s.last_actions}")

    # 2. One undo step per drag: FIST drag rotates, undo reverses both position and rotation.
    clk = Clock(dt=0.04)
    for wrist in [(0.5, 0.5)] * 8:
        s.update(int(clk() * 1000), [_fake_hand("fist", wrist)])
    for x, y in [(0.55, 0.48), (0.60, 0.45), (0.65, 0.42)]:
        s.update(int(clk() * 1000), [_fake_hand("fist", (x, y))])
    check("fist drag enters ROTATE", s.transform.active and s.transform.mode is not None
          and s.transform.mode.value == "rotate")
    s.update(int(clk() * 1000), [])
    rot = s.scene.get("box1").rotation
    check("fist release commits rotation", len(s.stack.history) == 2 and float(np.abs(rot).max()) > 0.0,
          f"rot={rot.tolist()}")
    s.stack.undo(s.scene)
    check("undo restores rotation only", np.allclose(s.scene.get("box1").rotation, 0.0)
          and abs(float(s.scene.get("box1").position[0])) > 0.0)
    s.stack.undo(s.scene)
    check("second undo restores position", np.allclose(s.scene.get("box1").position, 0.0))

    # 3. Swipe-left with an open palm undoes the last command.
    s2 = make_session()
    clk = Clock(dt=0.05)
    for pose, wrist in [("pinch", (0.5, 0.5))] * 8 + [("pinch", (0.6, 0.5))] * 2:
        s2.update(int(clk() * 1000), [_fake_hand(pose, wrist)])
    s2.update(int(clk() * 1000), [])
    check("setup for swipe undo", len(s2.stack.history) == 1)
    # Let the previous gesture fully end, then swipe an open palm right-to-left quickly.
    for _ in range(4):
        s2.update(int(clk() * 1000), [])
    swipe_actions: List[str] = []
    for x in (0.80, 0.72, 0.60, 0.50, 0.42, 0.34):
        s2.update(int(clk() * 1000), [_fake_hand("palm", (x, 0.5))])
        swipe_actions.extend(a for a in s2.last_actions if a.startswith("undo"))
    check("open-palm swipe-left undo fires", bool(swipe_actions) and len(s2.stack.history) == 0,
          f"actions={swipe_actions} last={s2.last_actions}")
    check("palm start deselects", not s2.selection.ids)

    # 4. Two-hand pinch scales the selection; hand loss commits.
    s3 = make_session()
    clk = Clock(dt=0.04)
    for _ in range(8):
        s3.update(int(clk() * 1000), [_fake_hand("pinch", (0.40, 0.5), "Left"),
                                      _fake_hand("pinch", (0.60, 0.5), "Right")])
    check("both hands pinch -> SCALE", s3.transform.active and s3.transform.mode is not None
          and s3.transform.mode.value == "scale", f"mode={s3.transform.mode} actions={s3.last_actions}")
    for a, b in [(0.36, 0.64), (0.32, 0.68), (0.30, 0.70)]:
        s3.update(int(clk() * 1000) + 100, [_fake_hand("pinch", (a, 0.5), "Left"),
                                            _fake_hand("pinch", (b, 0.5), "Right")])
    s3.update(int(clk() * 1000) + 100, [])
    check("two-hand scale commits", len(s3.stack.history) == 1 and float(s3.scene.get("box1").scale[0]) > 1.0,
          f"scale={s3.scene.get('box1').scale.tolist()}")

    # 5. POINT air-draw creates a mesh object on release.
    s4 = make_session(select_box=False)
    s4.scene.clear()
    clk = Clock(dt=0.04)
    started = False
    for i in range(14):
        # move the pointing hand so the traced index tip travels
        s4.update(int(clk() * 1000), [_fake_hand("point", (0.25 + 0.02 * i, 0.55))])
        started = started or "draw:start" in s4.last_actions
    check("point drag starts a stroke", s4.drawing and started)
    s4.update(int(clk() * 1000), [])
    check("releasing point creates a draw object", len(s4.scene) == 1 and s4.stack.can_undo
          and any(a.startswith("draw:draw_") for a in s4.last_actions),
          f"objects={[(o.id, len(o.mesh.faces)) for o in s4.scene.objects()]} actions={s4.last_actions}")
    check("draw object is valid trimesh", len(s4.scene.objects()[0].mesh.faces) > 0
          and np.all(np.isfinite(s4.scene.objects()[0].mesh.vertices)))

    # 6. Pointing still for a while without moving then releasing discards (too few points).
    s5 = make_session(select_box=False)
    s5.scene.clear()
    clk = Clock(dt=0.04)
    for _ in range(10):
        s5.update(int(clk() * 1000), [_fake_hand("point", (0.5, 0.5))])
    s5.update(int(clk() * 1000), [])
    check("point with no movement discards stroke", len(s5.scene) == 0 and "draw:discard" in s5.last_actions,
          f"actions={s5.last_actions}")

    # 7. Swipe cancels an active drag without committing.
    s6 = make_session()
    clk = Clock(dt=0.05)
    for _ in range(8):
        s6.update(int(clk() * 1000), [_fake_hand("pinch", (0.7, 0.5))])
    s6.update(int(clk() * 1000), [_fake_hand("pinch", (0.72, 0.5))])
    active_before = s6.transform.active
    for x in (0.80, 0.70, 0.58, 0.46, 0.34):
        s6.update(int(clk() * 1000), [_fake_hand("palm", (x, 0.5))])
    check("swipe during drag cancels it without commit", active_before and not s6.transform.active
          and len(s6.stack.history) == 0 and np.allclose(s6.scene.get("box1").position, 0.0),
          f"actions={s6.last_actions}")

    # 8. Bad / missing hands are handled safely; rendering and summary work.
    s7 = make_session()
    clk = Clock(dt=0.04)
    for _ in range(5):
        s7.update(int(clk() * 1000), [])
    weird = _fake_hand("palm", (0.5, 0.5))
    weird.landmarks[:] = np.nan
    s7.update(int(clk() * 1000), [weird])
    s7.update(int(clk() * 1000), [_fake_hand("palm", (0.5, 0.5))])
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = s7.render(frame)
    check("render returns annotated BGR frame", out.shape == frame.shape and out.dtype == np.uint8
          and int(out.max()) > 0 and int(frame.max()) == 0)
    summary = s7.summary()
    check("summary reports frames/latency/model", summary["frames"] == 7
          and summary["model"] == "RuleBasedGestureModel" and "latency" in summary
          and "false_triggers" in summary)
    check("latency tracks update and render stages",
          {"update", "render", "total"} <= set(s7.latency.summary()["stages"]))

    # 9. Deselect on palm start.
    s8 = make_session()
    clk = Clock(dt=0.04)
    palm_actions: List[str] = []
    for _ in range(8):
        s8.update(int(clk() * 1000), [_fake_hand("palm", (0.5, 0.5))])
        palm_actions.extend(s8.last_actions)
    check("palm on a selected object deselects", not s8.selection.ids and "deselect" in palm_actions,
          f"actions={palm_actions}")

    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
