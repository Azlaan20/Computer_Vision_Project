"""The two models behind small interfaces: hand landmarks (MediaPipe) and relative depth (MiDaS)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol
from urllib.request import urlopen

import cv2
import numpy as np

from .config import Inference
from .gestures import Hand

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / ".weights"
RECHECK = 5  # frames between two looks at the whole image while a section is in use
# name: (address with a fixed version, SHA-256)
MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    "small.onnx": (
        "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
        "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58",
    ),
}


class ModelError(RuntimeError):
    """A model file is missing, changed or cannot be loaded."""


def model_path(name: str, folder: Path | None = None) -> Path:
    path = (folder or WEIGHTS) / name
    if not path.is_file():
        raise ModelError(f"{name} is missing, run: python -m perception.download")
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODELS[name][1]:
        raise ModelError(f"{name} is not the pinned version")
    return path


def download(name: str, folder: Path | None = None) -> Path:
    folder = folder or WEIGHTS
    folder.mkdir(parents=True, exist_ok=True)
    url, digest = MODELS[name]
    with urlopen(url, timeout=120) as r:  # noqa: S310 - fixed https addresses from the table above
        data = r.read(100_000_000)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ModelError(f"the downloaded {name} is not the pinned version")
    (folder / name).write_bytes(data)
    return folder / name


class HandModel(Protocol):
    def detect(self, image: np.ndarray, t_ms: float) -> Hand | None: ...

    def close(self) -> None: ...


class DepthModel(Protocol):
    def estimate(self, image: np.ndarray) -> np.ndarray: ...


def views(section: float) -> list[tuple[float, float, float]]:
    """Left, top and size of the searched parts, as shares: the whole image, then four overlapping sections."""
    rest = 1 - section
    corners = [(x, y, section) for y in (0.0, rest) for x in (0.0, rest)]
    return [(0.0, 0.0, 1.0), *(corners if section < 1 else [])]


def brighten(image: np.ndarray, dark: float) -> np.ndarray:
    """Dark images only: more brightness and a light blur against the noise, which grows with it."""
    mean = float(image.mean())
    if mean >= dark:
        return image
    return cv2.convertScaleAbs(cv2.GaussianBlur(image, (5, 5), 0), alpha=min(110 / max(mean, 1.0), 8.0))


class HandTracker:
    """One hand per frame. ``score`` is the certainty of left or right.

    The palm search works on a small copy of the image and misses small hands. When it finds nothing, the next frame
    is searched in an enlarged section, and so on. A section in which a hand was found is used until the hand is lost.
    So the time per frame stays the same, but a small hand is found up to four frames later.

    MediaPipe does not give out its presence value. It returns no hand when that value is below ``min_presence``.
    """

    def __init__(self, settings: Inference | None = None, folder: Path | None = None, still: bool = False) -> None:
        """``still``: every image is searched anew, for photos that do not belong together."""
        import mediapipe as mp

        s = settings or Inference()
        self._mp, self._still, self._follow = mp, still, s.follow and not still
        self._views, self._view, self._dark = views(s.section), 0, s.dark
        self._in_section = 0
        vision = mp.tasks.vision
        path = model_path("hand_landmarker.task", folder)
        try:
            self._model = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    # bytes, because the library cannot open paths with special characters on Windows
                    base_options=mp.tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
                    running_mode=vision.RunningMode.VIDEO if self._follow else vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=s.min_detection,
                    min_hand_presence_confidence=s.min_presence,
                    min_tracking_confidence=s.min_tracking,
                )
            )
        except (RuntimeError, ValueError) as e:
            raise ModelError(f"the hand model cannot be loaded: {e}") from e

    def detect(self, image: np.ndarray, t_ms: float) -> Hand | None:
        image = brighten(image, self._dark)
        if self._still:
            hands = (self._search(image, v, None) for v in self._views)
            return next((h for h in hands if h is not None), None)
        if self._view and not self._follow:
            # A section can cut off a finger. Every few frames the whole image gets another chance.
            self._in_section += 1
            if self._in_section % RECHECK == 0 and (hand := self._search(image, self._views[0], None)) is not None:
                self._view = 0
                return hand
        hand = self._search(image, self._views[self._view], round(t_ms) if self._follow else None)
        if hand is None:
            self._view = (self._view + 1) % len(self._views)
        return hand

    def _search(self, image: np.ndarray, view: tuple[float, float, float], t_ms: int | None) -> Hand | None:
        h, w = image.shape[:2]
        x, y, size = view
        x0, y0, x1, y1 = round(x * w), round(y * h), round((x + size) * w), round((y + size) * h)
        rgb = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        frame = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        r = self._model.detect(frame) if t_ms is None else self._model.detect_for_video(frame, t_ms)
        if not r.hand_landmarks:
            return None
        side = r.handedness[0][0]
        a, b = (x1 - x0) / w, (y1 - y0) / h
        points = np.array([(x0 / w + p.x * a, y0 / h + p.y * b, p.z * a) for p in r.hand_landmarks[0]])
        return Hand(points, float(side.score), side.category_name)

    def close(self) -> None:
        self._model.close()


class DepthEstimator:
    """Relative inverse depth, scaled to 0 (far) to 1 (near) in every image.

    The values have no unit and cannot be compared between two images. They are not a distance.
    """

    def __init__(self, folder: Path | None = None, threads: int = 0) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        path = model_path("small.onnx", folder)
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def estimate(self, image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC) / 255.0
        x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
        raw = np.asarray(self._session.run(None, {self._input: x})[0]).squeeze()
        depth = cv2.resize(raw, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        return relative(depth)


def relative(depth: np.ndarray) -> np.ndarray:
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("invalid depth map")
    lo, hi = float(depth.min()), float(depth.max())
    return np.zeros_like(depth) if hi - lo < 1e-9 else (depth - lo) / (hi - lo)
