"""Camera interface with live hand/gesture readout and training capture.

A local OpenCV window that works with:

  * a laptop/USB webcam:           --source 0  (or 1, 2, ...)
  * a Windows Phone Link camera:   --source 1  (Device Manager > Cameras)
  * an Android phone on the same Wi-Fi running "IP Webcam":
        start the server on the phone, then
        --source http://<phone-ip>:8080/video
  * DroidCam / other MJPEG or RTSP apps: pass the URL shown by the app
        --source http://<phone-ip>:4747/video
  * a recorded video file:         --source path/to/clip.mp4

Both devices must be on the same Wi-Fi/LAN; if the stream will not open, check
that the phone server is running, the PC firewall allows the app, and the router
does not block client-to-client traffic (a phone hotspot usually works).

What the window shows:
  * the camera feed (mirrored selfie view, same as the rest of MIRAGE)
  * MediaPipe hand skeleton for each detected hand (K toggles)
  * handedness score, top gesture class, debounced active gesture
  * all five model probabilities as bars
  * current recording class, sample count/target, progress, last saved file,
    and a 96x96 preview of the exact RGB hand crop used for CNN training

Recording (optional; pass --person and --lighting to enable):
  * 1-5 selects the gesture class (point, pinch, fist, palm, idle)
  * SPACE starts capturing for that class; SPACE again stops and saves
  * X discards the capture in progress
  * captures auto-save at --samples and never overwrite existing files
  * files go to data/raw/<person>/<lighting>_<camera>/<gesture>_<stamp>.npz
    in the same format as mirage.gesture.recorder / docs/data_protocol.md

Examples:
  python -m mirage.camera_app --source 1
  python -m mirage.camera_app --source http://192.168.1.23:8080/video \
      --person animesh --lighting bright --camera front --samples 100
  python -m mirage camera --source 0 --no-tracking

Self-test:  python -m mirage.camera_app --self-test
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from mirage.config import RuntimeConfig
from mirage.gesture.events import (
    MODEL_CLASSES,
    NUM_MODEL_CLASSES,
    Gesture,
    Hand as Side,
    class_index,
)
from mirage.gesture.model import RuleBasedGestureModel
from mirage.gesture.recorder import (
    DEFAULT_ROOT,
    RECORDABLE,
    SampleCollector,
    _check_name,
    load_samples,
    save_samples,
)
from mirage.gesture.state_machine import GestureStateMachine
from mirage.tracking.camera import Camera, CameraError, Frame, Source, parse_source
from mirage.tracking.crop import hand_crop
from mirage.tracking.normalize import FEATURE_DIM, hand_features
from mirage.tracking.one_euro import HandSmoother

PANEL_WIDTH = 400
MIN_CANVAS_HEIGHT = 680
MAX_VIEW_WIDTH = 960
MAX_VIEW_HEIGHT = 720

# MediaPipe 21-landmark hand topology.
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

_BG = (26, 20, 16)
_PANEL = (30, 24, 20)
_DIVIDER = (70, 62, 55)
_TEXT = (235, 235, 235)
_DIM = (150, 150, 150)
_ACCENT = (255, 220, 40)
_GREEN = (90, 230, 120)
_RED = (70, 70, 255)
_AMBER = (60, 190, 255)
_BAR_BG = (58, 52, 46)
_BAR_FILL = (200, 170, 70)
_RIGHT_COLOR = (90, 230, 255)
_LEFT_COLOR = (255, 160, 80)


def _idle_probs() -> np.ndarray:
    p = np.zeros(NUM_MODEL_CLASSES, dtype=np.float64)
    p[class_index(Gesture.IDLE)] = 1.0
    return p


def _clamp01(value: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(0.0, min(1.0, v))


def _truncate(text: object, max_chars: int) -> str:
    s = str(text)
    if max_chars <= 0:
        return ""
    if len(s) <= max_chars:
        return s
    if max_chars <= 3:
        return s[:max_chars]
    return s[: max_chars - 3] + "..."


def _put_text(
    img: np.ndarray,
    text: object,
    org: Tuple[int, int],
    color: Tuple[int, int, int],
    scale: float = 0.45,
    thickness: int = 1,
    outline: bool = False,
) -> None:
    s = str(text)
    if outline:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                    thickness + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


@dataclass
class HandDisplay:
    """One tracked hand as shown in the interface."""

    handedness: str
    score: float
    landmarks: np.ndarray                    # (21, >=2) image coords in 0..1
    probs: np.ndarray                        # (5,) in MODEL_CLASSES order
    active: Optional[str] = None             # debounced active gesture, if any
    crop: Optional[np.ndarray] = None        # (96, 96, 3) RGB training crop
    features: Optional[np.ndarray] = None    # (63,) normalized features


@dataclass
class DisplayState:
    """Everything compose_interface() needs to draw one interface frame."""

    source_label: str = "camera"
    width: int = 0
    height: int = 0
    fps: float = 0.0
    process_ms: float = 0.0
    frame_index: int = 0
    hands: List[HandDisplay] = field(default_factory=list)
    selected: str = RECORDABLE[0]
    gestures: Tuple[str, ...] = RECORDABLE
    person: Optional[str] = None
    lighting: Optional[str] = None
    camera_position: str = "front"
    capturing: bool = False
    count: int = 0
    target: int = 100
    status: str = ""
    saved_path: str = ""
    show_skeleton: bool = True
    tracking_enabled: bool = True


@dataclass
class FrameAnalysis:
    """Result of processing one frame (shown by the panel)."""

    frame_index: int
    fps: float
    process_ms: float
    hands: List[HandDisplay]
    count: int = 0
    capturing: bool = False
    status: str = ""
    saved_path: str = ""


def _fit_frame(frame: np.ndarray, max_w: int = MAX_VIEW_WIDTH,
               max_h: int = MAX_VIEW_HEIGHT) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(1.0, float(max_w) / max(1, w), float(max_h) / max(1, h))
    if scale >= 1.0:
        return frame
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _draw_skeleton(img: np.ndarray, hand: HandDisplay) -> None:
    try:
        pts = np.asarray(hand.landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return
    if pts.ndim != 2 or pts.shape[0] < 21 or pts.shape[1] < 2:
        return
    xy = pts[:21, :2]
    if not np.all(np.isfinite(xy)):
        return
    h, w = img.shape[:2]
    px = np.clip(xy[:, 0] * w, 0, w - 1).astype(int)
    py = np.clip(xy[:, 1] * h, 0, h - 1).astype(int)
    color = _LEFT_COLOR if str(hand.handedness).lower() == "left" else _RIGHT_COLOR
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, (int(px[a]), int(py[a])), (int(px[b]), int(py[b])), color, 2, cv2.LINE_AA)
    for i in range(21):
        cv2.circle(img, (int(px[i]), int(py[i])), 3, color, -1, cv2.LINE_AA)


def _draw_rec_badge(img: np.ndarray, state: DisplayState) -> None:
    label = f"REC  {state.selected}  {state.count}/{state.target}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    x1, y1 = 12, 12
    x2, y2 = min(img.shape[1] - 1, x1 + tw + 34), min(img.shape[0] - 1, y1 + th + 20)
    cv2.rectangle(img, (x1, y1), (x2, y2), (24, 24, 110), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), _RED, 2)
    cv2.circle(img, (x1 + 16, (y1 + y2) // 2), 6, _RED, -1, cv2.LINE_AA)
    _put_text(img, label, (x1 + 28, y1 + th + 8), _TEXT, 0.55, 2, outline=False)


def _draw_panel(canvas: np.ndarray, x0: int, state: DisplayState) -> None:
    height, width = canvas.shape[:2]
    x_right = width - 1
    px = x0 + 14
    pr = x_right - 14
    inner_w = max(1, pr - px)

    def divider(y: int) -> None:
        cv2.line(canvas, (px, y), (pr, y), _DIVIDER, 1, cv2.LINE_AA)

    # ---- header ----
    _put_text(canvas, "MIRAGE CAMERA", (px, 30), _ACCENT, 0.66, 2)
    _put_text(canvas, _truncate(f"source: {state.source_label}", 48), (px, 52), _TEXT, 0.42)
    fps = state.fps if math.isfinite(state.fps) else 0.0
    ms = state.process_ms if math.isfinite(state.process_ms) else 0.0
    stats = f"{state.width}x{state.height} | {fps:.1f} FPS | {ms:.1f} ms | frame {state.frame_index}"
    _put_text(canvas, _truncate(stats, 58), (px, 72), _DIM, 0.38)
    divider(88)

    # ---- hand tracking ----
    _put_text(canvas, "HAND TRACKING", (px, 108), _ACCENT, 0.48)
    by_side = {str(h.handedness): h for h in state.hands}
    for i, (side, short, color) in enumerate((("Right", "R", _RIGHT_COLOR),
                                              ("Left", "L", _LEFT_COLOR))):
        y = 130 + i * 20
        hand = by_side.get(side)
        if not state.tracking_enabled:
            _put_text(canvas, f"{short}  tracking off (--no-tracking)", (px, y), _DIM, 0.4)
            continue
        if hand is None:
            _put_text(canvas, f"{short}  --", (px, y), _DIM, 0.4)
            continue
        try:
            probs = np.asarray(hand.probs, dtype=np.float64).reshape(-1)
            top_idx = int(np.argmax(probs)) if probs.size == NUM_MODEL_CLASSES else class_index(Gesture.IDLE)
        except (TypeError, ValueError):
            top_idx = class_index(Gesture.IDLE)
        top_name = MODEL_CLASSES[top_idx].value if 0 <= top_idx < NUM_MODEL_CLASSES else "idle"
        active = hand.active or "-"
        line = f"{short}  score {_clamp01(hand.score):.2f}  top:{top_name}  active:{active}"
        _put_text(canvas, _truncate(line, 46), (px, y), color, 0.4)

    best = max(state.hands, key=lambda h: float(h.score)) if state.hands else None
    best_label = best.handedness if best is not None else "-"
    _put_text(canvas, f"probabilities ({best_label})", (px, 172), _DIM, 0.36)
    try:
        best_probs = (np.asarray(best.probs, dtype=np.float64).reshape(-1)
                      if best is not None else np.zeros(NUM_MODEL_CLASSES))
        if best_probs.size != NUM_MODEL_CLASSES or not np.all(np.isfinite(best_probs)):
            best_probs = np.zeros(NUM_MODEL_CLASSES)
    except (TypeError, ValueError):
        best_probs = np.zeros(NUM_MODEL_CLASSES)
    top_index = int(np.argmax(best_probs)) if best is not None and np.any(best_probs > 0) else -1

    bar_x = px + 64
    bar_w = 232
    for idx, gesture in enumerate(MODEL_CLASSES):
        row_y = 194 + idx * 24
        p = _clamp01(best_probs[idx])
        _put_text(canvas, gesture.value, (px, row_y), _TEXT if idx == top_index else _DIM, 0.42)
        cv2.rectangle(canvas, (bar_x, row_y - 10), (bar_x + bar_w, row_y + 2), _BAR_BG, -1)
        fill = int(round(p * bar_w))
        if fill > 0:
            color = _GREEN if idx == top_index else _BAR_FILL
            cv2.rectangle(canvas, (bar_x, row_y - 10), (bar_x + fill, row_y + 2), color, -1)
        _put_text(canvas, f"{p * 100:3.0f}%", (bar_x + bar_w + 8, row_y), _TEXT, 0.4)
    divider(310)

    # ---- recording ----
    _put_text(canvas, "RECORDING", (px, 334), _ACCENT, 0.48)
    if state.person and state.lighting:
        _put_text(canvas, _truncate(f"{state.person} | {state.lighting} | {state.camera_position}", 48),
                  (px, 356), _TEXT, 0.4)
    else:
        _put_text(canvas, "disabled: pass --person --lighting", (px, 356), _AMBER, 0.4)
    _put_text(canvas, f"class: {state.selected}  (keys 1-5)", (px, 376), _ACCENT, 0.42)

    bar_x2, bar_w2, bar_y = px, 280, 390
    cv2.rectangle(canvas, (bar_x2, bar_y), (bar_x2 + bar_w2, bar_y + 16), _BAR_BG, -1)
    ratio = _clamp01(state.count / max(1, int(state.target)))
    fill_w = int(round(ratio * bar_w2))
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x2, bar_y), (bar_x2 + fill_w, bar_y + 16), _ACCENT, -1)
    cv2.rectangle(canvas, (bar_x2, bar_y), (bar_x2 + bar_w2, bar_y + 16), _DIVIDER, 1)
    _put_text(canvas, f"{state.count}/{state.target}", (bar_x2 + bar_w2 + 8, bar_y + 13), _TEXT, 0.42)

    status = str(state.status or "")
    low = status.lower()
    if low.startswith("saved"):
        status_color = _GREEN
    elif any(k in low for k in ("failed", "disabled", "waiting", "nothing", "discard", "off")):
        status_color = _AMBER
    else:
        status_color = _TEXT
    _put_text(canvas, _truncate(status, 36), (px, 430), status_color, 0.4)
    saved = state.saved_path or "(none yet)"
    _put_text(canvas, _truncate(f"last: {saved}", 38), (px, 448), _DIM, 0.34)

    # hand crop thumbnail (exactly what the CNN sees, shown as BGR)
    crop_x = pr - 96
    crop_y = 452
    _put_text(canvas, "crop", (crop_x, 446), _DIM, 0.34)
    crop = best.crop if best is not None else None
    drawn_crop = False
    if crop is not None:
        try:
            arr = np.asarray(crop)
            if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8 and arr.size > 0:
                if arr.shape[:2] != (96, 96):
                    arr = cv2.resize(arr, (96, 96), interpolation=cv2.INTER_AREA)
                canvas[crop_y:crop_y + 96, crop_x:crop_x + 96] = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                drawn_crop = True
        except (cv2.error, ValueError, TypeError):
            drawn_crop = False
    if not drawn_crop:
        cv2.rectangle(canvas, (crop_x, crop_y), (crop_x + 96, crop_y + 96), _BAR_BG, -1)
        _put_text(canvas, "no crop", (crop_x + 16, crop_y + 54), _DIM, 0.4)
    cv2.rectangle(canvas, (crop_x, crop_y), (crop_x + 96, crop_y + 96),
                  _ACCENT if drawn_crop else _DIVIDER, 1)
    divider(566)

    # ---- keys ----
    _put_text(canvas, "KEYS", (px, 588), _ACCENT, 0.48)
    _put_text(canvas, "1-5  select gesture class", (px, 608), _TEXT, 0.4)
    _put_text(canvas, "SPACE  record / stop + save", (px, 626), _TEXT, 0.4)
    _put_text(canvas, "X  discard     K  skeleton", (px, 644), _TEXT, 0.4)
    _put_text(canvas, "Q / ESC  quit", (px, 662), _DIM, 0.4)


def compose_interface(frame: np.ndarray, state: DisplayState) -> np.ndarray:
    """Draw the camera feed + skeleton + side panel. Pure function, never mutates frame."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 \
            or frame.dtype != np.uint8 or frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError("frame must be a uint8 BGR image with shape (H, W, 3)")

    img = frame.copy()
    if state.show_skeleton:
        for hand in state.hands:
            _draw_skeleton(img, hand)
    view = _fit_frame(img)
    if state.capturing:
        _draw_rec_badge(view, state)

    vh, vw = view.shape[:2]
    canvas_h = max(vh, MIN_CANVAS_HEIGHT)
    canvas_w = vw + PANEL_WIDTH
    canvas = np.full((canvas_h, canvas_w, 3), _BG, dtype=np.uint8)
    canvas[:vh, :vw] = view

    # Fill the space under the camera image (when the panel is taller) with BG.
    if vh < canvas_h:
        canvas[vh:, :vw] = _BG

    cv2.rectangle(canvas, (vw, 0), (canvas_w - 1, canvas_h - 1), _PANEL, -1)
    _draw_panel(canvas, vw, state)
    return canvas


class CameraInterface:
    """Live camera + hand overlay + optional training-sample capture."""

    def __init__(
        self,
        source: Source = 0,
        *,
        person: Optional[str] = None,
        lighting: Optional[str] = None,
        camera_position: str = "front",
        root: Union[str, Path] = DEFAULT_ROOT,
        target: int = 100,
        min_interval: float = 0.2,
        with_crops: bool = True,
        min_score: float = 0.8,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        tracking: bool = True,
        config: Optional[RuntimeConfig] = None,
        show_skeleton: bool = True,
    ) -> None:
        self.source: Source = parse_source(source)
        self.person = person
        self.lighting = lighting
        self.camera_position = str(camera_position)
        self.root = Path(root)
        if person is not None:
            _check_name("person", person)
        if lighting is not None:
            _check_name("lighting", lighting)
        _check_name("camera", self.camera_position)
        if isinstance(target, bool) or not isinstance(target, int) or target < 1:
            raise ValueError("target must be an int >= 1")
        if isinstance(min_interval, bool) or not isinstance(min_interval, (int, float)) \
                or not math.isfinite(min_interval) or min_interval < 0:
            raise ValueError("min_interval must be finite and >= 0")
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) \
                or not math.isfinite(min_score) or not 0.0 <= float(min_score) <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        if int(width) <= 0 or int(height) <= 0 or int(fps) <= 0:
            raise ValueError("width, height and fps must be > 0")
        self.target = int(target)
        self.min_interval = float(min_interval)
        self.with_crops = bool(with_crops)
        self.min_score = float(min_score)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.tracking = bool(tracking)
        self.show_skeleton = bool(show_skeleton)

        cfg = config or RuntimeConfig()
        sm = cfg.smoothing
        self.smoother = HandSmoother(
            min_cutoff=sm.min_cutoff,
            beta=sm.beta,
            world_beta=sm.world_beta,
            d_cutoff=sm.d_cutoff,
            max_gap_ms=sm.max_gap_ms,
        )
        g = cfg.gesture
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
        self.model = RuleBasedGestureModel()

        self.selected: str = RECORDABLE[0]
        self._collector: Optional[SampleCollector] = None
        self._capture_gesture: Optional[str] = None
        self._status = "ready"
        self._saved_path = ""
        self._frame_times: Deque[float] = deque(maxlen=30)
        self._fps = 0.0
        self._process_ms = 0.0
        self._frame_count = 0
        self._camera: Optional[Camera] = None
        self._tracker: Optional[Any] = None
        self._open = False

    # ---- lifecycle -----------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def capturing(self) -> bool:
        return self._collector is not None

    @property
    def count(self) -> int:
        return self._collector.count if self._collector is not None else 0

    @property
    def status(self) -> str:
        return self._status

    @property
    def saved_path(self) -> str:
        return self._saved_path

    @property
    def current_fps(self) -> float:
        return self._fps

    def open(self) -> "CameraInterface":
        if self._open:
            return self
        cam = Camera(
            device=self.source,
            width=self.width,
            height=self.height,
            fps=self.fps,
            mirror=True,
        )
        cam.open()
        try:
            tracker = None
            if self.tracking:
                from mirage.tracking.hand_tracker import HandTracker
                tracker = HandTracker()
        except Exception:
            cam.release()
            raise
        self._camera = cam
        self._tracker = tracker
        self._open = True
        self._status = "ready - show a hand" if self.tracking else "ready - tracking off"
        return self

    def close(self) -> None:
        if self._tracker is not None:
            try:
                self._tracker.close()
            except Exception:
                pass
            self._tracker = None
        if self._camera is not None:
            try:
                self._camera.release()
            except Exception:
                pass
            self._camera = None
        self._open = False

    def __enter__(self) -> "CameraInterface":
        return self.open()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ---- capture control -----------------------------------------------------
    def start_capture(self, gesture: Optional[str] = None) -> bool:
        if self._collector is not None:
            self._status = "already capturing"
            return False
        if not self.tracking:
            self._status = "recording needs tracking (remove --no-tracking)"
            return False
        if not self.person or not self.lighting:
            self._status = "recording disabled: pass --person and --lighting"
            return False
        cls = self.selected if gesture is None else str(gesture)
        if cls not in RECORDABLE:
            self._status = f"unknown gesture {cls!r}"
            return False
        self._collector = SampleCollector(self.target, self.min_interval, with_crops=self.with_crops)
        self._capture_gesture = cls
        self.selected = cls
        self._status = f"recording {cls}... show a hand"
        return True

    def stop_capture(self, save: bool = True) -> bool:
        if self._collector is None:
            return False
        if save:
            self._finish_capture()
        else:
            self._collector = None
            self._capture_gesture = None
            self._status = "capture discarded"
        return True

    def cancel_capture(self) -> bool:
        return self.stop_capture(save=False)

    def _finish_capture(self) -> None:
        collector = self._collector
        gesture = self._capture_gesture
        self._collector = None
        self._capture_gesture = None
        if collector is None or gesture is None:
            return
        if collector.count == 0:
            self._status = "nothing captured"
            return
        try:
            path = save_samples(
                self.root,
                self.person or "",
                self.lighting or "",
                self.camera_position,
                gesture,
                collector.array(),
                collector.handedness(),
                fps=float(self._fps),
                extra={"rejected": int(collector.rejected), "source": str(self.source)},
                crops=collector.crops(),
            )
        except Exception as exc:
            self._status = f"save failed: {exc}"
            return
        self._saved_path = str(path)
        self._status = f"saved {path.name} ({collector.count} samples)"

    def handle_key(self, key: int) -> bool:
        """Apply one key press. Returns False when the interface should quit."""
        key = int(key) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (ord("x"), ord("X")):
            if self._collector is not None:
                self.cancel_capture()
            return True
        if key in (ord("k"), ord("K")):
            self.show_skeleton = not self.show_skeleton
            return True
        ch = chr(key).lower() if 32 <= key < 127 else ""
        if ch in "12345":
            idx = int(ch) - 1
            if 0 <= idx < len(RECORDABLE):
                if self._collector is not None:
                    self._status = "stop (SPACE) or discard (X) before changing class"
                else:
                    self.selected = RECORDABLE[idx]
                    self._status = f"class: {self.selected}"
            return True
        if key == 32:  # SPACE
            if self._collector is not None:
                self.stop_capture(save=True)
            else:
                self.start_capture()
            return True
        return True

    # ---- frame processing ----------------------------------------------------
    def analyze(self, frame: Frame, hands: Optional[Sequence[Any]] = None) -> FrameAnalysis:
        """Process one frame: smooth, predict gesture, update capture state."""
        if not isinstance(frame, Frame):
            raise TypeError("frame must be a mirage.tracking.camera.Frame")
        t0 = time.perf_counter()

        if hands is None:
            if self._tracker is None:
                raise RuntimeError("CameraInterface is not open or tracking is disabled; "
                                   "pass hands=[] for raw preview")
            raw_hands = list(self._tracker.process(frame))
        else:
            raw_hands = list(hands)

        img = frame.image
        ts_ms = int(frame.timestamp_ms)
        t = ts_ms / 1000.0

        smoothed = list(self.smoother.update(raw_hands, ts_ms)) if raw_hands else []
        by_side: Dict[Side, Any] = {}
        for hand in smoothed:
            label = str(getattr(hand, "handedness", "")).strip().lower()
            if label in ("left", "right"):
                side = Side(label)
                if side not in by_side:
                    by_side[side] = hand

        for side in (Side.LEFT, Side.RIGHT):
            if side not in by_side:
                self.machines[side].reset(t)

        displays: List[HandDisplay] = []
        for side in (Side.RIGHT, Side.LEFT):
            hand = by_side.get(side)
            if hand is None:
                continue
            side_label = "Right" if side is Side.RIGHT else "Left"
            try:
                feats = hand_features(hand)
            except (ValueError, TypeError):
                feats = None
            if feats is None:
                p = _idle_probs()
            else:
                try:
                    p = np.asarray(self.model.predict(feats), dtype=np.float64)
                except Exception:
                    p = _idle_probs()
                if p.shape != (NUM_MODEL_CLASSES,) or not np.all(np.isfinite(p)):
                    p = _idle_probs()
            p32 = p.astype(np.float32)
            self.machines[side].update(t, p.tolist())
            active = self.machines[side].active
            try:
                crop = hand_crop(img, hand.landmarks, side_label) if self.with_crops else None
            except (ValueError, TypeError):
                crop = None
            try:
                landmarks = np.asarray(hand.landmarks, dtype=np.float32).copy()
            except (TypeError, ValueError):
                landmarks = np.zeros((0, 0), dtype=np.float32)
            displays.append(HandDisplay(
                handedness=side_label,
                score=float(getattr(hand, "score", 0.0)),
                landmarks=landmarks,
                probs=p32,
                active=active.value if active is not None else None,
                crop=crop,
                features=feats,
            ))

        self._frame_times.append(float(ts_ms))
        if len(self._frame_times) >= 2:
            dt = self._frame_times[-1] - self._frame_times[0]
            self._fps = (len(self._frame_times) - 1) * 1000.0 / dt if dt > 0 else 0.0
        else:
            self._fps = 0.0

        if self._collector is not None:
            candidates = [
                d for d in displays
                if d.score >= self.min_score and d.features is not None
                and (not self.with_crops or d.crop is not None)
            ]
            if not candidates:
                self._status = ("waiting for a hand..." if not displays
                                else "hand seen but crop unusable; move closer")
            else:
                best = max(candidates, key=lambda d: d.score)
                if self._collector.offer(t, best.features, best.handedness, best.crop):
                    self._status = (
                        f"recording {self._capture_gesture} {self._collector.count}/{self.target}"
                    )
                    if self._collector.done:
                        self._finish_capture()

        self._frame_count += 1
        self._process_ms = (time.perf_counter() - t0) * 1000.0
        return FrameAnalysis(
            frame_index=int(frame.index),
            fps=float(self._fps),
            process_ms=float(self._process_ms),
            hands=displays,
            count=self.count,
            capturing=self.capturing,
            status=self._status,
            saved_path=self._saved_path,
        )

    # ---- display / run -------------------------------------------------------
    def display_state(self, frame: np.ndarray, analysis: FrameAnalysis) -> DisplayState:
        h, w = frame.shape[:2]
        return DisplayState(
            source_label=str(self.source),
            width=int(w),
            height=int(h),
            fps=float(analysis.fps),
            process_ms=float(analysis.process_ms),
            frame_index=int(analysis.frame_index),
            hands=list(analysis.hands),
            selected=self.selected,
            gestures=RECORDABLE,
            person=self.person,
            lighting=self.lighting,
            camera_position=self.camera_position,
            capturing=bool(analysis.capturing),
            count=int(analysis.count),
            target=self.target,
            status=str(analysis.status),
            saved_path=str(analysis.saved_path),
            show_skeleton=self.show_skeleton,
            tracking_enabled=self.tracking,
        )

    def compose(self, frame: np.ndarray, analysis: FrameAnalysis) -> np.ndarray:
        return compose_interface(frame, self.display_state(frame, analysis))

    def run(
        self,
        *,
        window_name: str = "MIRAGE Camera",
        max_frames: int = 0,
        headless: bool = False,
        snapshot: Optional[Union[str, Path]] = None,
    ) -> int:
        """Run the camera loop. Returns 0 on clean exit, 1 on camera errors."""
        out_path = Path(snapshot) if snapshot is not None else None
        if out_path is not None and max_frames <= 0:
            max_frames = 20  # warm up so tracking has a frame to draw
        if headless and max_frames <= 0 and out_path is None:
            max_frames = 30

        last_img: Optional[np.ndarray] = None
        processed = 0
        failures = 0
        try:
            self.open()
            if not headless:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            while True:
                if self._camera is None:
                    break
                frame = self._camera.read()
                if frame is None:
                    failures += 1
                    if failures > 100:
                        print(f"ERROR: too many dropped frames from {self.source!r}")
                        return 1
                    time.sleep(0.01)
                    continue
                failures = 0
                analysis = self.analyze(frame, None if self._tracker is not None else [])
                img = self.compose(frame.image, analysis)
                last_img = img
                processed += 1

                if not headless:
                    try:
                        cv2.imshow(window_name, img)
                        key = cv2.waitKey(1) & 0xFF
                    except cv2.error as exc:
                        print(f"ERROR: preview window unavailable: {exc}")
                        return 1
                    if key != 255 and not self.handle_key(key):
                        break
                    try:
                        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        pass

                if max_frames > 0 and processed >= max_frames:
                    break
        except CameraError as exc:
            print(f"ERROR: {exc}")
            return 1
        except KeyboardInterrupt:
            pass
        finally:
            if out_path is not None and last_img is not None:
                try:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    ok = cv2.imwrite(str(out_path), last_img)
                    if ok:
                        print(f"Saved snapshot {out_path}")
                    else:
                        print(f"ERROR: could not write snapshot {out_path}")
                except Exception as exc:
                    print(f"ERROR: snapshot failed: {exc}")
            self.close()
            if not headless:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

        print(f"Camera closed: {processed} frames processed, {len(self._frame_times)} recent, "
              f"last status: {self._status}")
        if self._saved_path:
            print(f"Last saved recording: {self._saved_path}")
        return 0


# ---- CLI ----------------------------------------------------------------------
def add_cli_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source", default="0",
        help="camera index (0, 1, ...), video file, or phone stream URL "
             "(e.g. http://192.168.1.23:8080/video)",
    )
    parser.add_argument("--person", default=None, help="who is being recorded (enables recording)")
    parser.add_argument("--lighting", default=None, help="lighting label, e.g. bright, normal, dim")
    parser.add_argument("--camera", dest="camera_position", default="front",
                        help="camera position label, e.g. front, above")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="dataset root for recordings (default: data/raw)")
    parser.add_argument("--samples", type=int, default=100,
                        help="samples per recording (default 100)")
    parser.add_argument("--min-interval", type=float, default=0.2,
                        help="minimum seconds between captured samples")
    parser.add_argument("--min-score", type=float, default=0.8,
                        help="minimum handedness confidence to accept a sample")
    parser.add_argument("--no-crops", action="store_true",
                        help="do not save hand crops (not recommended for CNN training)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-tracking", action="store_true",
                        help="show the camera feed without MediaPipe hand tracking")
    parser.add_argument("--no-skeleton", action="store_true", help="do not draw hand skeletons")
    parser.add_argument("--headless", action="store_true", help="do not open a GUI window")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after N processed frames (0 = until Q/ESC)")
    parser.add_argument("--snapshot", type=Path, default=None,
                        help="save the last composed interface frame to this image path")
    parser.add_argument("--self-test", action="store_true", help="run offline synthetic checks")


def run_args(args: argparse.Namespace) -> int:
    try:
        ui = CameraInterface(
            source=args.source,
            person=args.person,
            lighting=args.lighting,
            camera_position=args.camera_position,
            root=args.root,
            target=args.samples,
            min_interval=args.min_interval,
            with_crops=not args.no_crops,
            min_score=args.min_score,
            width=args.width,
            height=args.height,
            fps=args.fps,
            tracking=not args.no_tracking,
            show_skeleton=not args.no_skeleton,
        )
    except (ValueError, TypeError) as exc:
        print(f"ERROR: {exc}")
        return 2
    return ui.run(max_frames=args.max_frames, headless=args.headless, snapshot=args.snapshot)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mirage.camera_app",
        description="Camera interface with hand/gesture overlay and training capture "
                    "(webcam, Phone Link, or Wi-Fi phone stream).",
    )
    add_cli_arguments(ap)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        print("Synthetic checks:")
        return 0 if _synthetic_checks() else 1
    return run_args(args)


# ---- self-test ----------------------------------------------------------------
def _fake_hand(pose: str = "pinch", wrist: Tuple[float, float] = (0.5, 0.5),
               handedness: str = "Right", score: float = 0.95) -> Any:
    from mirage.gesture.model import _synthetic_hand
    from mirage.tracking.hand_tracker import Hand as TrackedHand

    shapes = {
        "palm": ((0.0, 0.0, 0.0, 0.0), False),
        "fist": ((1.0, 1.0, 1.0, 1.0), False),
        "point": ((0.0, 1.0, 1.0, 1.0), False),
        "pinch": ((0.0, 1.0, 1.0, 1.0), True),
    }
    curl, pinch = shapes.get(pose, shapes["pinch"])
    norm = _synthetic_hand(curl, thumb_to_index=pinch).reshape(21, 3).astype(np.float32)
    world = norm.copy()
    if handedness == "Left":
        world[:, 0] *= -1.0
    img = np.zeros((21, 3), dtype=np.float32)
    scale = 0.25
    img[:, 0] = wrist[0] + scale * norm[:, 0]
    img[:, 1] = wrist[1] - scale * norm[:, 1]
    return TrackedHand(handedness=handedness, score=score, landmarks=img, world_landmarks=world)


def _synthetic_frame(index: int = 0, ts_ms: int = 0) -> Frame:
    img = np.full((480, 640, 3), 35, dtype=np.uint8)
    cv2.rectangle(img, (220, 140), (420, 360), (90, 60, 40), -1)
    return Frame(image=img, timestamp_ms=int(ts_ms), index=int(index))


def _synthetic_checks() -> bool:
    import tempfile

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    # ---- source parsing ----
    check("parse_source digits -> int", parse_source("1") == 1 and parse_source(" 2 ") == 2)
    check("parse_source int stays int", parse_source(0) == 0)
    url = "http://192.168.1.23:8080/video"
    check("parse_source URL stays string", parse_source(url) == url)
    check("parse_source file path stays string", parse_source("D:\\clips\\demo.mp4") == "D:\\clips\\demo.mp4")
    for bad in ("", "   ", -1, True, None):
        try:
            parse_source(bad)  # type: ignore[arg-type]
            check(f"parse_source rejects {bad!r}", False)
        except ValueError:
            check(f"parse_source rejects {bad!r}", True)

    # ---- constructor validation ----
    for label, kwargs in {
        "target 0": {"target": 0},
        "negative interval": {"min_interval": -0.1},
        "nan interval": {"min_interval": float("nan")},
        "score > 1": {"min_score": 1.5},
        "bad person": {"person": "../evil"},
        "bad lighting": {"lighting": "bright/../x"},
    }.items():
        try:
            CameraInterface(**kwargs)  # type: ignore[arg-type]
            check(f"rejects {label}", False)
        except ValueError:
            check(f"rejects {label}", True)

    # ---- capture auto-save with crops (no camera / tracker needed) ----
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ui = CameraInterface(
            source=url, person="tester", lighting="bright", camera_position="front",
            root=root, target=3, min_interval=0.0, with_crops=True, min_score=0.8,
        )
        check("source property normalized", ui.source == url)
        check("start_capture fails without tracking data? (tracking flag on)", ui.start_capture("pinch"))
        hand = _fake_hand("pinch")
        statuses = []
        for i, ts in enumerate((0, 80, 160, 240)):
            a = ui.analyze(_synthetic_frame(i, ts), [hand])
            statuses.append(a.status)
        check("capture auto-saves after target samples",
              not ui.capturing and ui.count == 0 and "saved" in ui.status.lower()
              and Path(ui.saved_path).is_file(), f"status={ui.status!r}")
        check("saved path layout and format",
              Path(ui.saved_path).parent.name == "bright_front"
              and Path(ui.saved_path).parent.parent.name == "tester"
              and Path(ui.saved_path).name.startswith("pinch_"))
        rec = load_samples(Path(ui.saved_path))
        check("saved recording has features + crops + metadata",
              rec["X"].shape == (3, FEATURE_DIM) and np.all(np.isfinite(rec["X"]))
              and rec["crops"] is not None and rec["crops"].shape == (3, 96, 96, 3)
              and rec["crops"].dtype == np.uint8
              and rec["meta"]["gesture"] == "pinch" and rec["meta"]["person"] == "tester"
              and rec["meta"]["lighting"] == "bright" and rec["meta"]["camera"] == "front"
              and rec["meta"]["n_samples"] == 3 and rec["meta"]["has_crops"] is True
              and rec["handedness"] == ["Right", "Right", "Right"],
              f"X={rec['X'].shape} meta={rec['meta']}")
        check("analysis reports hand, prob, active gesture, crop",
              a.hands and a.hands[0].handedness == "Right"
              and a.hands[0].probs.shape == (5,)
              and a.hands[0].active == "pinch"
              and a.hands[0].crop is not None and a.hands[0].crop.shape == (96, 96, 3),
              f"active={a.hands[0].active if a.hands else None} top={MODEL_CLASSES[int(np.argmax(a.hands[0].probs))].value if a.hands else None}")
        check("FPS estimate from frame timestamps",
              abs(a.fps - ((3 * 1000.0) / 240.0)) < 1e-6, f"fps={a.fps:.2f}")

        # no hand -> no samples, waiting status
        ui2 = CameraInterface(root=root, person="tester", lighting="dim", target=2,
                              min_interval=0.0, with_crops=False)
        check("start capture without crops", ui2.start_capture("fist"))
        a_none = ui2.analyze(_synthetic_frame(0, 0), [])
        check("no hand adds no sample and shows waiting", ui2.count == 0 and "waiting" in ui2.status)
        low = _fake_hand("fist", score=0.4)
        ui2.analyze(_synthetic_frame(1, 100), [low])
        check("low-score hand rejected", ui2.count == 0)
        # single good sample then stop+save partial
        ui2.analyze(_synthetic_frame(2, 200), [_fake_hand("fist")])
        check("good hand captured", ui2.count == 1)
        before_files = sorted(root.rglob("*.npz"))
        check("stop_capture(save=True) saves partial", ui2.stop_capture(save=True)
              and len(sorted(root.rglob("*.npz"))) == len(before_files) + 1)
        part = load_samples(Path(ui2.saved_path))
        check("partial recording is valid", part["X"].shape == (1, FEATURE_DIM)
              and part["crops"] is None and part["meta"]["gesture"] == "fist")
        check("stop_capture without capture returns False", not ui2.stop_capture())

        # discard path
        ui2.start_capture("palm")
        ui2.analyze(_synthetic_frame(3, 300), [_fake_hand("palm")])
        n_files = len(sorted(root.rglob("*.npz")))
        check("cancel/discard removes capture without saving",
              ui2.cancel_capture() and not ui2.capturing and ui2.count == 0
              and len(sorted(root.rglob("*.npz"))) == n_files and "discard" in ui2.status.lower())

        # no person/lighting -> recording disabled
        ui3 = CameraInterface(root=root)
        check("recording disabled without person/lighting",
              not ui3.start_capture() and "disabled" in ui3.status.lower())
        # no-tracking -> recording disabled
        ui4 = CameraInterface(root=root, person="tester", lighting="dim", tracking=False)
        check("recording disabled with --no-tracking",
              not ui4.start_capture() and "tracking" in ui4.status.lower())

        # key handling
        ui.selected = "point"
        check("key 3 selects fist", ui.handle_key(ord("3")) and ui.selected == "fist")
        check("SPACE starts capture", ui.handle_key(32) and ui.capturing and ui._capture_gesture == "fist")
        check("digit ignored while capturing", ui.handle_key(ord("1")) and ui.selected == "fist")
        check("X cancels capture", ui.handle_key(ord("x")) and not ui.capturing)
        sk = ui.show_skeleton
        check("K toggles skeleton", ui.handle_key(ord("k")) and ui.show_skeleton is not sk)
        check("Q quits", ui.handle_key(ord("q")) is False)
        check("ESC quits", ui.handle_key(27) is False)

        # ---- composed interface ----
        frame = _synthetic_frame(4, 400).image
        probs = np.array([0.05, 0.80, 0.05, 0.05, 0.05], dtype=np.float32)
        landmarks = _fake_hand("pinch").landmarks
        crop = np.full((96, 96, 3), 120, dtype=np.uint8)
        state = DisplayState(
            source_label=url, width=640, height=480, fps=29.8, process_ms=12.3,
            frame_index=42, hands=[HandDisplay("Right", 0.95, landmarks, probs, "pinch", crop)],
            selected="pinch", person="tester", lighting="bright", camera_position="front",
            capturing=True, count=7, target=100, status="recording pinch 7/100",
            saved_path=str(root / "x.npz"), show_skeleton=True, tracking_enabled=True,
        )
        orig = frame.copy()
        out = compose_interface(frame, state)
        check("composed shape/dtype and input untouched",
              out.shape == (MIN_CANVAS_HEIGHT, 640 + PANEL_WIDTH, 3) and out.dtype == np.uint8
              and np.array_equal(frame, orig))
        check("composed image has panel + overlay content", int(out.max()) > 100
              and int(np.count_nonzero(out)) > 0)
        state_noskel = DisplayState(**{**state.__dict__, "show_skeleton": False})
        out_noskel = compose_interface(frame, state_noskel)
        check("skeleton changes the camera area", not np.array_equal(
            out[:480, :640], out_noskel[:480, :640]))
        state_norec = DisplayState(**{**state.__dict__, "capturing": False})
        out_norec = compose_interface(frame, state_norec)
        check("REC badge appears only while capturing", not np.array_equal(
            out[:60, :220], out_norec[:60, :220]))
        check("no-hand state renders", compose_interface(
            frame, DisplayState(source_label="0", width=640, height=480)).shape
            == (MIN_CANVAS_HEIGHT, 640 + PANEL_WIDTH, 3))
        check("long labels are truncated safely", compose_interface(frame, DisplayState(
            source_label="x" * 200, status="y" * 200, saved_path="z" * 200,
            person="p" * 50, lighting="l" * 50)).shape[1] == 640 + PANEL_WIDTH)
        small = np.zeros((100, 160, 3), dtype=np.uint8)
        out_small = compose_interface(small, DisplayState(width=160, height=100))
        check("small frames are padded to panel height",
              out_small.shape == (MIN_CANVAS_HEIGHT, 160 + PANEL_WIDTH, 3))
        big = np.zeros((1500, 2000, 3), dtype=np.uint8)
        out_big = compose_interface(big, DisplayState(width=2000, height=1500))
        check("large frames are scaled to fit", out_big.shape == (MAX_VIEW_HEIGHT, MAX_VIEW_WIDTH + PANEL_WIDTH, 3))
        try:
            compose_interface(np.zeros((10, 10), dtype=np.uint8), state)
            check("bad frame shape rejected", False)
        except ValueError:
            check("bad frame shape rejected", True)

        # ---- full interface via analyze + compose ----
        view = ui.compose(_synthetic_frame(5, 500).image, a)
        check("CameraInterface.compose produces interface image",
              view.shape[1] == 640 + PANEL_WIDTH and view.dtype == np.uint8)

    return all(results)


if __name__ == "__main__":
    sys.exit(main())
