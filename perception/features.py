"""Classical features: ORB key points, ratio test, and a homography that rejects wrong matches."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Matches:
    found: int  # key points in the new image
    pairs: np.ndarray  # n x 4: x, y in the old image, x, y in the new image
    inliers: np.ndarray  # n flags, agree with one common homography
    homography: np.ndarray | None

    @property
    def shift(self) -> tuple[float, float] | None:
        """Median movement of the inliers in pixels, which is mostly the background or the camera."""
        if not self.inliers.any():
            return None
        p = self.pairs[self.inliers]
        dx, dy = np.median(p[:, 2:] - p[:, :2], axis=0)
        return float(dx), float(dy)


class FeatureMatcher:
    def __init__(self, count: int = 400, ratio: float = 0.75, tolerance_px: float = 3.0) -> None:
        self._orb = cv2.ORB_create(nfeatures=count)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio, self.tolerance = ratio, tolerance_px
        self._old: tuple[tuple, np.ndarray | None] | None = None

    def reset(self) -> None:
        self._old = None

    def update(self, image: np.ndarray) -> Matches | None:
        """Match with the image of the last call. None on the first image."""
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        points, features = self._orb.detectAndCompute(grey, None)
        old, self._old = self._old, (points, features)
        if old is None:
            return None
        empty = Matches(len(points), np.zeros((0, 4)), np.zeros(0, bool), None)
        if features is None or old[1] is None or len(features) < 2 or len(old[1]) < 2:
            return empty
        good = [
            m[0]
            for m in self._matcher.knnMatch(old[1], features, k=2)
            if len(m) == 2 and m[0].distance < self.ratio * m[1].distance
        ]
        if not good:
            return empty
        pairs = np.array([[*old[0][m.queryIdx].pt, *points[m.trainIdx].pt] for m in good])
        inliers, h = np.zeros(len(good), bool), None
        if len(good) >= 8:
            cv2.setRNGSeed(0)  # RANSAC draws random samples. The same frames must give the same result
            h, mask = cv2.findHomography(pairs[:, :2], pairs[:, 2:], cv2.RANSAC, self.tolerance)
            if h is not None:
                inliers = mask.ravel().astype(bool)
        return Matches(len(points), pairs, inliers, h)
