# Cut list

## Explicitly out of scope

- Sculpting
- Boolean operations
- Modifiers
- Rigging
- Animation
- Material editor
- Text-to-3D
- Live online model library search (licensing and API limits)

## Stretch (not started)

- Sketch-to-shape search: draw a rough shape and retrieve the closest models using
  a CNN embedding.

## Scope boundary of the current build

The project plan describes a browser-based editor (Three.js, TensorFlow.js,
hosted HTTPS demo). This repository is a **console Python build with a local
OpenCV preview window**:

- `mirage/render.py` + `mirage/live.py` provide a desktop preview of the scene
  wireframe over the camera feed (glow, scanlines, floor grid, hand skeleton,
  HUD) and live gesture transforms / air drawing. This locally covers air-draw
  display, GLB/OBJ import/export visualization, library search/place, transforms
  and a holographic-style look.
- The preview is a 2D overlay, not a shader-based 3D engine: no depth occlusion,
  no shading/materials, and no browser/Three.js frontend. Those remain out of
  scope; if the claim is "browser app", the frontend is cut.
- The live session defaults to `RuleBasedGestureModel`; the ONNX export script
  exists but an ONNX runtime wrapper is not wired into `LiveSession` yet.

Two-hand scaling is handled by `GestureTransformController` when both hands are
pinching; the separate `two_pinch` / `two_rotate` event vocabulary entries are
not emitted by the state machine. MediaPipe hand tracking is pretrained and is
not claimed as trained work.
