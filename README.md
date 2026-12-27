# MIRAGE

Motion-Interpreted Real-time Air Gesture Editor — a webcam-driven hand-gesture
recognition, personalization and console 3D scene editor prototype.

> **Scope note:** this repository implements the console/Python build. The original
> project plan describes a browser app (Three.js / TensorFlow.js / hosted HTTPS
> demo); that frontend is not implemented here. A local desktop build is included:
> `python -m mirage live` opens an OpenCV preview window with a holographic-style
> wireframe overlay (glow, scanlines, floor grid, hand skeleton, HUD) on the camera
> feed, and drives the editor from live hand gestures. The overlay is a 2D OpenCV
> effect, not a shader-based 3D engine.

## What is pretrained vs trained here

- **Pretrained / reused (not our work):** MediaPipe `HandLandmarker` (21 hand
  landmarks), MobileNetV3-small ImageNet backbone initialization, OpenCV, trimesh.
- **Trained in this project:** the landmark MLP (`ml/scripts/train_mlp.py`), the
  hand-crop CNN baseline (`ml/scripts/train_cnn.py`), and per-user prototype
  personalization (`mirage/gesture/personalize.py`).

## Pipeline

```text
Camera (BGR, mirrored)
  -> MediaPipe HandLandmarker (21 landmarks + world landmarks)
  -> HandSmoother (One Euro filter)
  -> normalize_landmarks (wrist origin, palm length 1, mirror left hands -> 63 floats)
  -> GestureModel (rule-based stand-in or trained MLP) -> 5 probabilities
  -> GestureStateMachine (debounce, hold time, hysteresis) + SwipeDetector -> GestureEvent
  -> LiveSession (mirage/live.py) or console command dispatcher -> Scene / Selection / CommandStack
  -> draw (stroke capture, RDP simplify, extrude/revolve) / library / eval / export GLB
  -> HoloRenderer (mirage/render.py) -> OpenCV preview window
```

`MODEL_CLASSES` order: `[point, pinch, fist, palm, idle]`. `LiveSession` uses
`RuleBasedGestureModel` by default; a custom model with the same `predict(63)`
interface can be passed in programmatically (an ONNX runtime wrapper is not wired
yet). The transform controller combines both hands for scale, while the separate
`two_pinch`/`two_rotate` vocabulary events are not emitted by the state machine.

Live gesture controls (`python -m mirage live`):

- one-hand **pinch** drag: move the selected object(s)
- one-hand **fist** drag: rotate (horizontal = yaw, vertical = pitch); both fists also add roll
- both hands **pinch**: scale uniformly and translate by midpoint
- **point** drag: air-draw a stroke; releasing extrudes it into a 3D object
- open-palm **swipe left**: undo (or cancel an active drag / discard a stroke)
- open **palm**: deselect

`q` or `ESC` closes the preview window; `--no-preview` runs headless.

## Quick start

```powershell
scripts\setup.ps1
.venv\Scripts\python.exe -m mirage selftest       # all built-in synthetic checks
.venv\Scripts\python.exe -m mirage demo          # scripted headless editor demo
.venv\Scripts\python.exe -m mirage repl          # interactive console editor
.venv\Scripts\python.exe -m mirage live          # webcam + gestures + preview window
.venv\Scripts\python.exe -m mirage record --person <name> --lighting <light>
.venv\Scripts\python.exe -m pytest -q tests      # test suite
```

Offline ML workflow (run from the project root):

```powershell
.venv\Scripts\python.exe -m ml.scripts.prepare_dataset
.venv\Scripts\python.exe -m ml.scripts.prepare_dataset --crops
.venv\Scripts\python.exe -m ml.scripts.train_mlp
.venv\Scripts\python.exe -m ml.scripts.train_cnn
.venv\Scripts\python.exe -m ml.scripts.evaluate
.venv\Scripts\python.exe -m ml.scripts.personalize_eval
.venv\Scripts\python.exe -m ml.scripts.export_onnx
```

Every implemented module also has its own offline checks:
`.venv\Scripts\python.exe -m <module>` or `--self-test`.

## Data and results status

**Do not report accuracy numbers yet.** Current recordings come from a single
person (`animesh`), with no val/test split; the crop dataset has no `point`
samples. `results/cnn_metrics.json` explicitly warns that its 99.3% figure is
train-only and not an unseen-person result. Required before any headline metric:
at least 6 people, all 5 classes including careful `idle`, 2–3 lighting
conditions, 2 camera positions, splits by person (never by frame), plus measured
false triggers/minute, latency, model size and before/after personalization.

Raw recordings live in `data/raw/` and are gitignored: do not publish raw video
or crops of other people without consent.

## Cut list (out of scope)

Sculpting, boolean operations, modifiers, rigging, animation, material editor,
text-to-3D, live online model library search. Stretch goal: sketch-to-shape
retrieval via CNN embeddings.

See `docs/architecture.md`, `docs/data_protocol.md` and `docs/cut_list.md` for details.
