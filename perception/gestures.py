"""From 21 hand landmarks to a gesture and a confidence. Plain geometry, no training.

The bend of a finger is measured from the angle between its segments, so the result depends neither on the position,
the size and the rotation of the hand in the image nor on the image size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Gesture as Settings

NONE, UNKNOWN = "none", "unknown"
WRIST, MIDDLE_BASE = 0, 9
THUMB_TIP, INDEX_TIP = 4, 8
FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16),
           "little": (17, 18, 19, 20)}  # fmt: skip
# wanted state of index, middle, ring and little finger. The thumb is not used, its angle is unreliable from the front.
SHAPES = {"one finger": (1, 0, 0, 0), "two fingers": (1, 1, 0, 0), "open hand": (1, 1, 1, 1), "fist": (0, 0, 0, 0)}


@dataclass(frozen=True)
class Hand:
    """``points``: 21 x 3, x and y as a share of the image width and height, z relative to the wrist."""

    points: np.ndarray
    score: float
    side: str = ""

    def __post_init__(self) -> None:
        if self.points.shape != (21, 3) or not np.isfinite(self.points).all():
            raise ValueError("a hand needs 21 finite landmarks with x, y and z")


@dataclass(frozen=True)
class Reading:
    label: str  # a shape, "unknown" for a hand without a clear shape, or "none" without a usable hand
    confidence: float
    reason: str = ""  # why there is no usable hand
    extended: tuple[float, ...] = ()  # index to little finger, 0 folded, 1 straight


def normalise(points: np.ndarray, aspect: float) -> np.ndarray:
    """Origin in the wrist, palm length 1. ``aspect``: image width over height, so that angles are true angles."""
    p = points * np.array([aspect, 1.0, aspect])
    p = p - p[WRIST]
    size = float(np.linalg.norm(p[MIDDLE_BASE]))
    if size < 1e-6:
        raise ValueError("wrist and palm coincide")
    return p / size


def bend(p: np.ndarray, finger: str) -> float:
    """0 for a straight finger, 1 when the finger tip points back to the palm."""
    a, b, c, d = (p[i] for i in FINGERS[finger])
    first, last = b - a, d - c
    n = float(np.linalg.norm(first) * np.linalg.norm(last))
    if n < 1e-9:
        return 1.0
    return math.acos(min(max(float(first @ last) / n, -1.0), 1.0)) / math.pi


def usable(hand: Hand | None, s: Settings, aspect: float) -> str:
    """Empty when the shape of the hand can be judged, otherwise the reason why not."""
    if hand is None:
        return "no hand"
    if hand.score < s.min_hand_score:
        return "low hand score"
    xy = hand.points[:, :2]
    if int(((xy < 0) | (xy > 1)).any(axis=1).sum()) > s.max_outside:
        return "hand is cut off"
    size = np.linalg.norm((xy[MIDDLE_BASE] - xy[WRIST]) * [aspect, 1.0])
    return "hand is too small" if size < s.min_hand_size else ""


def recognise(hand: Hand | None, s: Settings, aspect: float) -> Reading:
    reason = usable(hand, s, aspect)
    if reason or hand is None:
        return Reading(NONE, 0.0, reason)
    p = normalise(hand.points, aspect)
    names = ("index", "middle", "ring", "little")
    ext = tuple(1 / (1 + math.exp(min((bend(p, f) - s.straight) / s.softness, 50.0))) for f in names)
    # The confidence is that of the finger that fits worst, times the score of the hand detector.
    fit = {k: min(e if want else 1 - e for e, want in zip(ext, shape)) for k, shape in SHAPES.items()}
    label = max(fit, key=lambda k: fit[k])
    confidence = fit[label] * hand.score
    if confidence < s.min_confidence:
        return Reading(UNKNOWN, confidence, "no clear shape", ext)
    if label == "open hand" and float(np.linalg.norm((p[THUMB_TIP] - p[INDEX_TIP])[:2])) < s.pinch:
        return Reading(UNKNOWN, confidence, "thumb touches index finger", ext)
    return Reading(label, confidence, "", ext)
