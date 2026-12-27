# Architecture (console Python build)

## Module map

| Package | Responsibility | Status |
| --- | --- | --- |
| `mirage/tracking/` | Webcam capture, MediaPipe wrapper, One Euro smoothing, 63-float landmark normalization, 96x96 hand crops | Implemented |
| `mirage/gesture/` | Event vocabulary, rule-based model, state machine, swipe detector, personalization, sample recorder | Implemented |
| `mirage/editor/` | Scene graph, selection, transforms, snapping, command stack (undo/redo), GLB/OBJ export | Implemented |
| `mirage/draw/` | Stroke capture, RDP simplification, extrude/revolve mesh generation | Implemented |
| `mirage/library/` | Static CC0 index, fuzzy search, GLB/OBJ loader and mesh normalization | Implemented |
| `mirage/eval/` | False-trigger counting, latency percentiles, report aggregation with data warnings | Implemented |
| `mirage/console/` | Key bindings, status display, interactive REPL | Implemented |
| `mirage/render.py` | OpenCV holographic-style wireframe overlay, projection, hand skeleton, HUD, preview window | Implemented |
| `mirage/live.py` | `LiveSession` (track -> gestures -> editor actions) and full camera preview loop | Implemented |
| `mirage/config.py`, `mirage/cli.py`, `mirage/storage/profiles.py` | Runtime config, `python -m mirage` CLI, per-user profile persistence | Implemented |
| `ml/scripts/`, `ml/configs/base.yaml` | Offline dataset build, MLP/CNN training, evaluation, personalization simulation, ONNX export | Implemented (needs multi-person data) |

`mirage.tracking`, `mirage.gesture`, `mirage.editor`, `mirage.draw`,
`mirage.library`, `mirage.eval`, `mirage.console` and `mirage.storage` use lazy
PEP 562 exports in `__init__.py`, so importing a package does not pull in heavy
dependencies until a name is used.

## Runtime data flow

1. `Camera.read()` -> `Frame(image, timestamp_ms, index)`.
2. `HandTracker.process(frame)` -> list of `Hand(handedness, score, landmarks, world_landmarks)`.
3. `HandSmoother.update(hands, t_ms)` -> smoothed `Hand`s.
4. `hand_features(hand)` -> `(63,)` float32 (wrist at origin, wrist->middle-MCP = 1, left mirrored).
5. `GestureModel.predict(features)` -> `(5,)` probabilities in `MODEL_CLASSES` order.
   `RuleBasedGestureModel` is the current stand-in; `GestureMLP` (via ONNX) replaces it without changing downstream code.
6. `GestureStateMachine.update(t, probs)` -> START/HOLD/END `GestureEvent`s; `SwipeDetector.update(t, x, y, is_open)` -> one-shot `swipe_left` TRIGGER.
7. `LiveSession.update(t, hands)` feeds events into `GestureTransformController` (pinch = move,
   fist = rotate, two-hand pinch = scale) and the air-draw path (`StrokeCapture` -> RDP ->
   extrude), all committed to `CommandStack` operations on `Scene` and `Selection`.
8. `HoloRenderer.render(frame, scene, ...)` projects visible object wireframes over the
   camera frame with glow/scanlines/floor grid/hand skeleton/HUD; `PreviewWindow` displays it.
9. `KeyInput` / REPL expose the same scene/command stack without a camera.
10. `eval/` tracks false triggers and per-stage latency; `exporter.export_scene` writes GLB/OBJ.

## Offline ML flow

```text
data/raw/<person>/<lighting>_<camera>/<gesture>_<ts>.npz
  -> prepare_dataset.py (person-disjoint train/val/test) -> data/processed/dataset.npz (+ dataset_crops.npz with --crops)
  -> train_mlp.py -> models/base/mlp.pt, results/mlp_metrics.json
  -> train_cnn.py -> models/base/cnn.pt, results/cnn_metrics.json
  -> evaluate.py -> results/eval_<model>_<split>.json (unseen people, confusion, idle errors, CI)
  -> personalize_eval.py -> results/personalize_eval.json (accuracy vs 5/10/15/20 samples)
  -> export_onnx.py -> models/base/mlp.onnx (+ int8) with parity and latency checks
```

## Preview layer

`mirage/render.py` provides a local OpenCV preview window (`PreviewWindow`) and a
pure-numpy/OpenCV wireframe renderer (`HoloRenderer`). It projects scene mesh edges
with a perspective camera, adds a blurred glow halo, scanlines and a floor grid,
draws tracked hand skeletons and HUD text, and shows live `TransformPreview`
candidates while dragging. It works headless for tests/recording; in the live loop
a headless OpenCV build falls back to running without the window.

Limitations: it is a 2D overlay on the camera image (no depth occlusion, hidden
wireframe is not removed, no lighting/shaders/materials), and there is no browser
Three.js/TensorFlow.js frontend. This covers item display for items 3–7 of the
original idea locally, but it is not a full 3D rendering engine.
