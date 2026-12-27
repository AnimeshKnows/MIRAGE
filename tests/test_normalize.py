"""Tests for mirage.tracking.normalize (landmark normalization contract)."""
from __future__ import annotations

import numpy as np
import pytest

from mirage.tracking.normalize import FEATURE_DIM, hand_features, normalize_landmarks, pinch_distance
from mirage.tracking.hand_tracker import Hand


@pytest.fixture
def right_hand() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.normal(size=(21, 3)).astype(np.float32)


def test_translation_and_scale_invariance(right_hand: np.ndarray) -> None:
    ref = normalize_landmarks(right_hand, "Right")
    assert np.allclose(ref[0], 0.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(ref[9]), 1.0, atol=1e-5)
    assert np.allclose(normalize_landmarks(right_hand + [3.0, -2.0, 1.0], "Right"), ref, atol=1e-5)
    assert np.allclose(normalize_landmarks(right_hand * 2.5, "Right"), ref, atol=1e-5)


def test_left_hand_mirrors_onto_right(right_hand: np.ndarray) -> None:
    mirrored = right_hand.copy()
    mirrored[:, 0] *= -1
    assert np.allclose(normalize_landmarks(mirrored, "Left"), normalize_landmarks(right_hand, "Right"), atol=1e-5)


def test_rejects_bad_inputs(right_hand: np.ndarray) -> None:
    assert normalize_landmarks(np.zeros((21, 3)), "Right") is None
    bad = right_hand.copy()
    bad[3, 1] = np.nan
    assert normalize_landmarks(bad, "Right") is None
    with pytest.raises(ValueError):
        normalize_landmarks(right_hand, "Middle")
    with pytest.raises(ValueError):
        normalize_landmarks(np.zeros((10, 3)), "Right")


def test_hand_features_and_pinch_distance(right_hand: np.ndarray) -> None:
    hand = Hand(handedness="Right", score=0.9, landmarks=right_hand,
                world_landmarks=right_hand.copy())
    feats = hand_features(hand)
    assert feats.shape == (FEATURE_DIM,) == (63,)
    pts = feats.reshape(21, 3)
    assert np.isclose(pinch_distance(pts), np.linalg.norm(pts[4] - pts[8]))
