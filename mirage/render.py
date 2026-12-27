"""Holographic preview renderer: projects the 3D scene onto a camera frame.

Pure OpenCV drawing on a BGR frame, so it works headless (tests, recording) and
in a normal desktop window (`PreviewWindow`):

  * perspective wireframe of every visible object's mesh edges, colored by the
    object color, selected objects brighter and thicker
  * optional live transform preview (`TransformPreview` per object id)
  * fake glow (blurred halo added back), scanlines and a floor grid
  * tracked-hand skeleton overlay (MediaPipe 21-landmark connections)
  * HUD text (FPS, gesture, object counts, hints)

Projection: right-handed world, +X right, +Y up, +Z toward the viewer
(camera at positive Z looking along -Z with target near the origin, like a
standard OpenCV/OpenGL camera). This matches the transform controller, where
dragging a hand right on screen moves objects along world +X.

Self-test:  python -m mirage.render
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import trimesh
from trimesh import transformations as tf

from mirage.editor.scene import Object3D, Scene
from mirage.editor.selection import Selection

DEFAULT_EYE = (0.0, 0.6, 5.5)
DEFAULT_TARGET = (0.0, 0.0, 0.0)
DEFAULT_UP = (0.0, 1.0, 0.0)

# MediaPipe 21-point hand skeleton connections (same topology as HAND_CONNECTIONS).
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

Color = Tuple[int, int, int]


@dataclass
class View:
    """Simple perspective camera description in world space."""

    eye: Tuple[float, float, float] = DEFAULT_EYE
    target: Tuple[float, float, float] = DEFAULT_TARGET
    up: Tuple[float, float, float] = DEFAULT_UP
    fov_deg: float = 55.0
    near: float = 0.05

    def __post_init__(self) -> None:
        for name in ("eye", "target", "up"):
            v = np.asarray(getattr(self, name), dtype=np.float64)
            if v.shape != (3,) or not np.all(np.isfinite(v)):
                raise ValueError(f"view.{name} must be 3 finite numbers")
        if not (1.0 < float(self.fov_deg) < 179.0):
            raise ValueError("view.fov_deg must be between 1 and 179")
        if float(self.near) <= 0.0:
            raise ValueError("view.near must be > 0")


@dataclass
class Segment:
    """One world-space wireframe edge ready for projection."""

    a: np.ndarray
    b: np.ndarray
    color_bgr: Color = (255, 255, 0)
    selected: bool = False
    holo: bool = True
    object_id: str = ""


def view_matrix(view: View) -> np.ndarray:
    """4x4 world -> camera matrix; in camera space +x right, +y up, +z forward."""
    eye = np.asarray(view.eye, dtype=np.float64)
    target = np.asarray(view.target, dtype=np.float64)
    up = np.asarray(view.up, dtype=np.float64)
    forward = target - eye
    n = float(np.linalg.norm(forward))
    if n < 1e-9:
        raise ValueError("view.eye and view.target must be different")
    forward /= n
    right = np.cross(forward, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-9:
        raise ValueError("view.up must not be parallel to the view direction")
    right /= rn
    true_up = np.cross(right, forward)
    mat = np.eye(4, dtype=np.float64)
    mat[0, :3] = right
    mat[1, :3] = true_up
    mat[2, :3] = forward
    mat[:3, 3] = -mat[:3, :3] @ eye
    return mat


def world_to_camera(points: np.ndarray, view: View) -> np.ndarray:
    """Transform (N, 3) world points into camera space (+z forward)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    mat = view_matrix(view)
    return pts @ mat[:3, :3].T + mat[:3, 3]


def project_camera_points(cam: np.ndarray, width: int, height: int, view: View) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project camera-space points to pixels. Returns (pixels, depth, valid)."""
    cam = np.asarray(cam, dtype=np.float64)
    if cam.ndim == 1:
        cam = cam.reshape(1, 3)
    depth = cam[:, 2]
    valid = depth > float(view.near)
    focal = 0.5 * float(height) / math.tan(math.radians(float(view.fov_deg)) * 0.5)
    z = np.where(valid, depth, 1.0)
    px = width * 0.5 + focal * cam[:, 0] / z
    py = height * 0.5 - focal * cam[:, 1] / z
    pixels = np.stack([px, py], axis=1)
    pixels[~valid] = np.nan
    return pixels, depth, valid


def project_points(points: np.ndarray, width: int, height: int, view: Optional[View] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World (N, 3) -> (pixels (N, 2), depth (N,), valid (N,))."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be > 0")
    cam = world_to_camera(points, view or View())
    return project_camera_points(cam, width, height, view or View())


def _clip_segment_camera(a: np.ndarray, b: np.ndarray, near: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Clip a camera-space segment against z >= near."""
    za, zb = float(a[2]), float(b[2])
    if za < near and zb < near:
        return None
    if za < near:
        t = (near - za) / (zb - za)
        a = a + t * (b - a)
        a[2] = near
    elif zb < near:
        t = (near - zb) / (za - zb)
        b = b + t * (a - b)
        b[2] = near
    return a, b


def project_segment(a: np.ndarray, b: np.ndarray, width: int, height: int, view: Optional[View] = None) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Project one clipped world segment to integer pixel endpoints, or None."""
    view = view or View()
    cam = world_to_camera(np.stack([a, b]), view)
    clipped = _clip_segment_camera(cam[0].copy(), cam[1].copy(), float(view.near))
    if clipped is None:
        return None
    px, _, valid = project_camera_points(np.stack(clipped), width, height, view)
    if not np.all(valid):
        return None
    return (float(px[0, 0]), float(px[0, 1])), (float(px[1, 0]), float(px[1, 1]))


def _transform_matrix(position: Sequence[float], rotation: Sequence[float], scale: Sequence[float]) -> np.ndarray:
    mat = tf.euler_matrix(float(rotation[0]), float(rotation[1]), float(rotation[2]))
    mat[:3, :3] *= np.asarray(scale, dtype=np.float64)[np.newaxis, :]
    mat[:3, 3] = np.asarray(position, dtype=np.float64)
    return mat


def _bgr_from_rgba(color: Sequence[float]) -> Color:
    rgba = np.clip(np.asarray(color, dtype=np.float64), 0.0, 1.0)
    return (int(round(rgba[2] * 255)), int(round(rgba[1] * 255)), int(round(rgba[0] * 255)))


def _parse_selection(selection: object) -> Set[str]:
    if selection is None:
        return set()
    if isinstance(selection, Selection):
        return set(selection.ids)
    if isinstance(selection, str):
        return {selection}
    return {str(x) for x in selection}  # type: ignore[union-attr]


def scene_segments(
    scene: Scene,
    previews: Optional[Mapping[str, object]] = None,
    selection: object = None,
    *,
    max_edges: int = 1200,
) -> List[Segment]:
    """World-space wireframe edges for visible scene objects.

    `previews` maps object id -> object with position/rotation/scale attributes
    (e.g. `TransformPreview`) and overrides the transform for live dragging.
    Very dense meshes are strided down to `max_edges` edges.
    """
    sel = _parse_selection(selection)
    out: List[Segment] = []
    for obj in scene.visible_objects():
        if not isinstance(obj, Object3D) or len(obj.mesh.faces) == 0:
            continue
        pv = previews.get(obj.id) if previews else None
        if pv is not None:
            mat = _transform_matrix(pv.position, pv.rotation, pv.scale)
            verts = np.asarray(obj.mesh.vertices, dtype=np.float64) @ mat[:3, :3].T + mat[:3, 3]
        else:
            verts = np.asarray(obj.world_mesh().vertices, dtype=np.float64)
        edges = np.asarray(obj.mesh.edges_unique, dtype=np.int64)
        if len(edges) == 0:
            continue
        if max_edges > 0 and len(edges) > max_edges:
            stride = int(math.ceil(len(edges) / max_edges))
            edges = edges[::stride]
        color = _bgr_from_rgba(obj.color)
        is_sel = obj.id in sel
        for i, j in edges:
            out.append(Segment(verts[int(i)].copy(), verts[int(j)].copy(), color, is_sel, bool(obj.holo), obj.id))
    return out


def ground_grid(y: float = -1.2, extent: float = 4.0, step: float = 0.5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Floor grid segments on the plane y = constant."""
    if step <= 0 or extent <= 0:
        raise ValueError("extent and step must be > 0")
    lines: List[Tuple[np.ndarray, np.ndarray]] = []
    n = int(round(extent / step))
    for i in range(-n, n + 1):
        t = i * step
        lines.append((np.array([-extent, y, t], dtype=np.float64), np.array([extent, y, t], dtype=np.float64)))
        lines.append((np.array([t, y, -extent], dtype=np.float64), np.array([t, y, extent], dtype=np.float64)))
    return lines


def _draw_text(img: np.ndarray, text: str, org: Tuple[int, int], color: Color = (255, 255, 0),
               scale: float = 0.5, thickness: int = 1) -> None:
    cv2.putText(img, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


class HoloRenderer:
    """Draws the holographic wireframe of a scene onto a BGR camera frame."""

    def __init__(
        self,
        view: Optional[View] = None,
        *,
        glow: bool = True,
        scanlines: bool = True,
        show_grid: bool = True,
        grid_color: Color = (70, 45, 15),
        hand_color: Color = (255, 220, 40),
        hud_color: Color = (255, 240, 120),
        max_edges: int = 1200,
        background_alpha: float = 1.0,
    ) -> None:
        self.view = view or View()
        self.glow = bool(glow)
        self.scanlines = bool(scanlines)
        self.show_grid = bool(show_grid)
        self.grid_color = tuple(int(c) for c in grid_color)
        self.hand_color = tuple(int(c) for c in hand_color)
        self.hud_color = tuple(int(c) for c in hud_color)
        self.max_edges = int(max_edges)
        self.background_alpha = float(background_alpha)

    # ---- layers -----------------------------------------------------------
    def render(
        self,
        frame: np.ndarray,
        scene: Optional[Scene] = None,
        *,
        selection: object = None,
        previews: Optional[Mapping[str, object]] = None,
        hands: Optional[Mapping[object, np.ndarray]] = None,
        hud_lines: Sequence[str] = (),
        active_gesture: Optional[str] = None,
    ) -> np.ndarray:
        img = np.asarray(frame)
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("frame must be a uint8 BGR image with shape (H, W, 3)")
        height, width = img.shape[:2]
        base = img.copy()
        if self.background_alpha < 1.0:
            base = cv2.convertScaleAbs(base, alpha=max(0.0, self.background_alpha))

        layer = np.zeros_like(base)
        glow_layer = np.zeros_like(base)

        if self.show_grid:
            for a, b in ground_grid():
                seg = project_segment(a, b, width, height, self.view)
                if seg is not None:
                    p1, p2 = (int(round(seg[0][0])), int(round(seg[0][1]))), (int(round(seg[1][0])), int(round(seg[1][1])))
                    cv2.line(layer, p1, p2, self.grid_color, 1, cv2.LINE_AA)

        if scene is not None:
            for seg in scene_segments(scene, previews, selection, max_edges=self.max_edges):
                proj = project_segment(seg.a, seg.b, width, height, self.view)
                if proj is None:
                    continue
                p1 = (int(round(proj[0][0])), int(round(proj[0][1])))
                p2 = (int(round(proj[1][0])), int(round(proj[1][1])))
                thick = 2 if seg.selected else 1
                target = glow_layer if seg.holo else layer
                cv2.line(target, p1, p2, seg.color_bgr, thick + (1 if seg.selected else 0), cv2.LINE_AA)
                if seg.holo:
                    cv2.line(layer, p1, p2, seg.color_bgr, thick, cv2.LINE_AA)

        if hands:
            self._draw_hands(layer, hands, width, height)

        out = base
        if self.glow:
            halo = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=5.0, sigmaY=5.0)
            halo = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=11.0, sigmaY=11.0) // 2 + halo
            out = cv2.add(out, halo)
        out = cv2.add(out, layer)

        if hud_lines:
            self._draw_hud(out, hud_lines, active_gesture)

        if self.scanlines:
            out[1::3] = (out[1::3].astype(np.float32) * 0.78).astype(np.uint8)
        return out

    # ---- overlay helpers --------------------------------------------------
    def _draw_hands(self, layer: np.ndarray, hands: Mapping[object, np.ndarray], width: int, height: int) -> None:
        for key, landmarks in hands.items():
            try:
                pts = np.asarray(landmarks, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if pts.ndim != 2 or pts.shape[0] < 21 or pts.shape[1] < 2 or not np.all(np.isfinite(pts[:, :2])):
                continue
            px = np.clip(pts[:, 0] * width, 0, width - 1).astype(int)
            py = np.clip(pts[:, 1] * height, 0, height - 1).astype(int)
            color = (255, 120, 40) if str(key).lower().endswith("left") else self.hand_color
            for a, b in HAND_CONNECTIONS:
                cv2.line(layer, (int(px[a]), int(py[a])), (int(px[b]), int(py[b])), color, 1, cv2.LINE_AA)
            for i in range(21):
                cv2.circle(layer, (int(px[i]), int(py[i])), 2, color, -1, cv2.LINE_AA)

    def _draw_hud(self, img: np.ndarray, lines: Sequence[str], active_gesture: Optional[str]) -> None:
        height, width = img.shape[:2]
        y = 22
        for line in lines:
            _draw_text(img, str(line), (12, y), self.hud_color, 0.48, 1)
            y += 20
        if active_gesture:
            _draw_text(img, str(active_gesture).upper(), (12, height - 16), self.hand_color, 0.7, 2)


class PreviewWindow:
    """Thin OpenCV window wrapper around HoloRenderer (desktop only)."""

    def __init__(self, title: str = "MIRAGE - holographic preview", renderer: Optional[HoloRenderer] = None,
                 window: str = "opencv") -> None:
        self.title = title
        self.renderer = renderer or HoloRenderer()
        self.window = window
        self._open = False
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def show(self, frame: np.ndarray, scene: Optional[Scene] = None, **kwargs: object) -> int:
        """Render, display, pump events. Returns the pressed key or -1.

        `q` or ESC marks the window closed. In environments without GUI support
        the call fails with cv2.error, which callers can catch to run headless.
        """
        img = self.renderer.render(frame, scene, **kwargs)  # type: ignore[arg-type]
        return self.show_image(img)

    def show_image(self, img: np.ndarray) -> int:
        """Display an already-rendered BGR image and pump events."""
        if not self._open:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            self._open = True
        cv2.imshow(self.title, img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            self._closed = True
        try:
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                self._closed = True
        except cv2.error:
            pass
        return -1 if key == 255 else key

    def close(self) -> None:
        if self._open:
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass
            self._open = False
        self._closed = True


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    from mirage.editor.scene import make_primitive

    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    W, H = 640, 480
    view = View(eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_deg=60.0)

    px, depth, valid = project_points(np.array([[0.0, 0.0, 0.0]]), W, H, view)
    check("origin projects to image center", valid[0] and np.allclose(px[0], [W / 2, H / 2], atol=1e-6)
          and abs(depth[0] - 5.0) < 1e-9)
    px, _, _ = project_points(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), W, H, view)
    check("+X is right, +Y is up", px[0, 0] > W / 2 and px[1, 1] < H / 2)
    _, _, valid = project_points(np.array([[0.0, 0.0, 10.0]]), W, H, view)
    check("point behind camera is invalid", not valid[0])

    seg = project_segment(np.array([-2.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]), W, H, view)
    check("segment in front projects", seg is not None and seg[0][0] < W / 2 < seg[1][0])
    # A segment crossing the camera plane is clipped at near rather than exploding.
    cropped = project_segment(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 10.0]), W, H, view)
    check("segment crossing near plane is clipped or dropped", cropped is None or all(map(math.isfinite, cropped[0] + cropped[1])))
    check("segment fully behind camera dropped",
          project_segment(np.array([0.0, 0.0, 6.0]), np.array([1.0, 0.0, 7.0]), W, H, view) is None)

    scene = Scene()
    box = make_primitive("box", size=1.0, color=(0.0, 1.0, 1.0, 1.0), object_id="box")
    sphere = make_primitive("sphere", size=0.6, color=(1.0, 0.2, 0.8, 1.0), object_id="ball")
    sphere.position = np.array([1.2, 0.0, 0.0])
    hidden = make_primitive("cone", size=0.5, object_id="hidden")
    hidden.visible = False
    for o in (box, sphere, hidden):
        scene.add(o)
    segs = scene_segments(scene, selection={"box"})
    check("wireframe skips hidden and marks selection",
          segs and all(s.object_id in ("box", "ball") for s in segs)
          and any(s.selected for s in segs) and not any(s.object_id == "hidden" for s in segs))
    check("wireframe carries object color (BGR)", segs[0].color_bgr == (255, 255, 0))

    pv = type("P", (), {})()
    pv.position = np.array([2.0, 0.0, 0.0]); pv.rotation = np.zeros(3); pv.scale = np.ones(3)
    previewed = scene_segments(scene, previews={"box": pv}, selection={"box"})
    px_orig, _, _ = project_points(box.world_mesh().vertices, W, H, view)
    px_prev, _, _ = project_points(box.mesh.vertices + np.array([2.0, 0.0, 0.0]), W, H, view)
    check("transform preview moves projected geometry",
          px_prev[:, 0].mean() > px_orig[:, 0].mean() + 20
          and all(s.a[0] > 1.4 for s in previewed if s.object_id == "box"))

    frame = np.full((H, W, 3), 40, dtype=np.uint8)
    renderer = HoloRenderer(view=view, glow=True, scanlines=True, show_grid=True)
    out = renderer.render(frame, scene, selection={"box"}, hands=None,
                          hud_lines=["fps 30.0 | gesture pinch", "objects 2"], active_gesture="pinch")
    check("render keeps shape/dtype and does not mutate input", out.shape == frame.shape and out.dtype == np.uint8
          and int(frame.max()) == 40)
    check("render draws wireframe/hud/grid", int(out.max()) > 100 and int(np.abs(out.astype(int) - frame.astype(int)).max()) > 50)

    plain = HoloRenderer(view=view, glow=False, scanlines=False, show_grid=False)
    lit = plain.render(frame, scene, selection={"box"})
    check("selection adds pixels", int(np.count_nonzero(lit != frame)) > 100)
    all_off = HoloRenderer(view=view, glow=False, scanlines=False, show_grid=False)
    blank = all_off.render(frame, Scene(), selection=set())
    check("empty scene without overlays leaves frame unchanged", np.array_equal(blank, frame))

    scan = HoloRenderer(view=view, glow=False, scanlines=True, show_grid=False)
    white = np.full((H, W, 3), 200, dtype=np.uint8)
    lined = scan.render(white, None)
    check("scanlines darken every third row", lined[1::3].mean() < lined[0::3].mean() - 20)

    hands = {"Right": np.column_stack([
        np.linspace(0.3, 0.7, 21), np.linspace(0.3, 0.7, 21), np.zeros(21)])}
    with_hand = plain.render(frame, Scene(), hands=hands)
    check("hand skeleton is drawn", int(np.count_nonzero(with_hand != frame)) > 50)

    try:
        plain.render(np.zeros((10, 10), dtype=np.uint8))
        check("bad frame rejected", False)
    except ValueError:
        check("bad frame rejected", True)

    try:
        View(eye=(0, 0, 0), target=(0, 0, 0))
        view_matrix(View(eye=(0, 0, 0), target=(0, 0, 0)))
        check("degenerate view rejected", False)
    except ValueError:
        check("degenerate view rejected", True)

    check("HAND_CONNECTIONS covers 21 landmarks",
          len(HAND_CONNECTIONS) == 21 and max(max(a, b) for a, b in HAND_CONNECTIONS) == 20)
    check("PreviewWindow constructs without a display", PreviewWindow().renderer.view.fov_deg > 0)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)
