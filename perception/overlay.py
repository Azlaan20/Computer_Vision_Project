"""Drawing. Nothing here changes a result."""

from __future__ import annotations

import cv2
import numpy as np

from .chain import Result
from .config import View
from .gestures import FINGERS, NONE

GREEN, ORANGE, WHITE, GREY = (90, 200, 90), (40, 150, 250), (255, 255, 255), (170, 170, 170)


def text(image: np.ndarray, words: str, x: int, y: int, colour=WHITE, size: float = 0.5) -> None:
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def draw(r: Result, view: View | None = None, label: str = "") -> np.ndarray:
    """Copy of the image with the chosen layers. ``label`` says where the image comes from, e.g. "replay"."""
    v = view or View()
    out = r.frame.image.copy()
    h, w = out.shape[:2]
    if v.matches and r.matches is not None:
        for (x0, y0, x1, y1), good in zip(r.matches.pairs, r.matches.inliers):
            if good:
                cv2.line(out, (round(x0), round(y0)), (round(x1), round(y1)), GREY, 1, cv2.LINE_AA)
    if v.landmarks and r.hand is not None:
        p = [(round(x * w), round(y * h)) for x, y in r.hand.points[:, :2]]
        for bones in FINGERS.values():
            chain = (0, *bones)
            for a, b in zip(chain, chain[1:]):
                cv2.line(out, p[a], p[b], ORANGE, 2, cv2.LINE_AA)
        for q in p:
            cv2.circle(out, q, 3, GREEN, -1, cv2.LINE_AA)
    if v.labels:
        text(out, f"frame: {r.reading.label} {r.reading.confidence:.2f} {r.reading.reason}", 8, 20)
        colour = GREEN if r.stable.label != NONE else WHITE
        text(out, f"stable: {r.stable.label} ({r.stable.state}, {r.stable.share:.0%} of votes)", 8, 42, colour)
    if v.timing:
        text(out, f"{r.ms['total']:.0f} ms", w - 80, 20)
    if label:
        text(out, label, 8, h - 10)
    if v.depth and r.depth is not None:
        colours = cv2.applyColorMap((255 * r.depth).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        text(colours, "relative depth, no unit", 8, 20)
        out = np.hstack([out, colours])
    return out
