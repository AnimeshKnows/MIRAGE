"""Hand crop for the CNN baseline: a square region around the landmarks, resized to size x size.

Left hands are flipped so every crop looks like a right hand (same convention as normalize.py).
Input frames are the mirrored BGR frames from Camera; output is RGB uint8.

Self-test:  python -m mirage.tracking.crop
"""
from __future__ import annotations

import sys
from typing import List, Optional

import cv2
import numpy as np

CROP_SIZE = 96
_MIN_SIDE_PX = 16.0        # hands smaller than this in the frame are not worth cropping
_MIN_INSIDE = 0.5          # at least half of the landmarks must be inside the frame


def hand_crop(
    image_bgr: np.ndarray,
    landmarks: np.ndarray,
    handedness: str,
    size: int = CROP_SIZE,
    margin: float = 0.25,
) -> Optional[np.ndarray]:
    """Return a (size, size, 3) uint8 RGB crop around the hand, or None if the hand is unusable.

    landmarks: (21, 3) image-space landmarks (x, y in 0..1), i.e. Hand.landmarks.
    margin:    extra border around the landmark box, as a fraction of its larger side.
    Areas outside the frame are filled with black.
    """
    if handedness not in ("Left", "Right"):
        raise ValueError(f"handedness must be 'Left' or 'Right', got {handedness!r}")
    if size < 8:
        raise ValueError("size must be >= 8")
    img = np.asarray(image_bgr)
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"image must be uint8 (H, W, 3), got {img.dtype} {img.shape}")
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 1 or pts.shape[1] < 2:
        raise ValueError(f"landmarks must have shape (N, >=2), got {pts.shape}")
    pts = pts[:, :2]
    if not np.all(np.isfinite(pts)):
        return None

    h, w = img.shape[:2]
    inside = np.mean((pts[:, 0] >= 0) & (pts[:, 0] <= 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= 1))
    if inside < _MIN_INSIDE:
        return None

    px = pts * np.array([w, h], dtype=np.float64)
    lo, hi = px.min(axis=0), px.max(axis=0)
    side = float((hi - lo).max()) * (1.0 + 2.0 * margin)
    if side < _MIN_SIDE_PX:
        return None
    cx, cy = (lo + hi) / 2.0
    s = size / side
    m = np.array([[s, 0.0, size / 2.0 - cx * s],
                  [0.0, s, size / 2.0 - cy * s]], dtype=np.float64)
    crop = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    if handedness == "Left":
        crop = crop[:, ::-1]
    return np.ascontiguousarray(crop)


# ---- self-test ----------------------------------------------------------------
def _synthetic_checks() -> bool:
    results: List[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")

    H, W = 480, 640
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[200:280, 300:380] = (255, 0, 0)          # BGR blue square, 80x80 px, center (340, 240)

    def lm(x0, y0, x1, y1):                      # 21 landmarks spread over a pixel box
        xs = np.linspace(x0, x1, 21) / W
        ys = np.linspace(y0, y1, 21) / H
        return np.stack([xs, ys, np.zeros(21)], axis=1).astype(np.float32)

    pts = lm(300, 200, 380, 280)
    c = hand_crop(img, pts, "Right")
    check("shape, dtype", c is not None and c.shape == (CROP_SIZE, CROP_SIZE, 3) and c.dtype == np.uint8)
    check("BGR -> RGB (blue square appears as RGB (0,0,255))", tuple(c[CROP_SIZE // 2, CROP_SIZE // 2]) == (0, 0, 255))
    check("margin leaves a dark border", tuple(c[2, 2]) == (0, 0, 0))

    img2 = img.copy()
    img2[200:280, 300:340] = (0, 255, 0)         # left half of the square is green
    r = hand_crop(img2, pts, "Right")
    l = hand_crop(img2, pts, "Left")
    check("left hand is mirrored", np.array_equal(l, r[:, ::-1]))
    check("right hand: green on the left side", r[CROP_SIZE // 2, 30, 1] > 200 and r[CROP_SIZE // 2, 66, 2] > 200)

    edge = hand_crop(img, lm(-20, 200, 60, 280), "Right")
    check("hand partly outside frame is padded, not crashed", edge is not None and edge.shape == (CROP_SIZE, CROP_SIZE, 3))
    check("hand mostly outside frame returns None", hand_crop(img, lm(-300, 200, -100, 280), "Right") is None)
    check("tiny hand returns None", hand_crop(img, lm(300, 200, 306, 206), "Right") is None)
    bad = pts.copy()
    bad[3, 0] = np.nan
    check("NaN landmarks return None", hand_crop(img, bad, "Right") is None)
    check("custom size", hand_crop(img, pts, "Right", size=64).shape == (64, 64, 3))

    for label, fn in {
        "bad handedness": lambda: hand_crop(img, pts, "Middle"),
        "bad image": lambda: hand_crop(img[:, :, 0], pts, "Right"),
        "float image": lambda: hand_crop(img.astype(np.float32), pts, "Right"),
        "bad landmarks": lambda: hand_crop(img, np.zeros((21,)), "Right"),
    }.items():
        try:
            fn()
            check(f"{label} raises", False)
        except ValueError:
            check(f"{label} raises", True)
    return all(results)


if __name__ == "__main__":
    print("Synthetic checks:")
    sys.exit(0 if _synthetic_checks() else 1)