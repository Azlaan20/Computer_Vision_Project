"""Frames from a camera, a video file or a folder of images, and the check of their time stamps."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class CaptureError(RuntimeError):
    """The source cannot be opened or has stopped."""


@dataclass(frozen=True)
class Frame:
    index: int  # position in the source, so a lost frame leaves a gap
    t_ms: float
    image: np.ndarray  # height x width x 3, BGR, 8 bit


def check_image(image: object) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3:
        raise ValueError("a frame must be an 8 bit image with three dimensions")
    if image.shape[2] != 3 or image.shape[0] < 16 or image.shape[1] < 16:
        raise ValueError(f"unusable frame shape {image.shape}")
    return image


class Source(Protocol):
    name: str
    live: bool

    def frames(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


class VideoSource:
    """A video file. Time stamps follow from the frame number and the frame rate, so every run is the same."""

    live = False

    def __init__(self, path: Path | str, fps: float | None = None) -> None:
        self.name = Path(path).name
        if not Path(path).is_file():
            raise CaptureError(f"no such file: {self.name}")
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise CaptureError(f"cannot decode {self.name}")
        self.fps = fps or self._cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= self.fps <= 1000:
            self.close()
            raise CaptureError(f"{self.name} has no usable frame rate, please give one")
        self.expected = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def frames(self) -> Iterator[Frame]:
        i = 0
        while True:
            ok, image = self._cap.read()
            if not ok:
                return
            yield Frame(i, 1000 * i / self.fps, image)
            i += 1

    def close(self) -> None:
        self._cap.release()


class CameraSource:
    """A webcam. A few failed reads are skipped, more end the capture with an error."""

    live = True

    def __init__(self, number: int = 0, width: int = 640, height: int = 480, max_failures: int = 10) -> None:
        if number < 0:
            raise CaptureError("camera numbers start at 0")
        self.name = f"camera {number}"
        self._max = max_failures
        self._cap = cv2.VideoCapture(number)
        if not self._cap.isOpened():
            self._cap.release()
            raise CaptureError(f"cannot open {self.name}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # against lag, some drivers ignore it

    def frames(self) -> Iterator[Frame]:
        i = failures = 0
        start = time.perf_counter()
        while True:
            ok, image = self._cap.read()
            if ok:
                failures = 0
                yield Frame(i, 1000 * (time.perf_counter() - start), image)
            else:
                failures += 1
                if failures > self._max:
                    raise CaptureError(f"{self.name} stopped sending frames")
                time.sleep(0.01)
            i += 1

    def close(self) -> None:
        self._cap.release()


class ImageSource:
    """Images of a folder in the order of their names, for example frames that were extracted before."""

    live = False

    def __init__(self, folder: Path | str, fps: float = 30.0) -> None:
        folder = Path(folder)
        self.name = folder.name
        self.fps = fps
        self._files = sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not self._files:
            raise CaptureError(f"no images in {self.name}")

    def frames(self) -> Iterator[Frame]:
        for i, p in enumerate(self._files):
            image = cv2.imread(str(p))
            if image is not None:  # an unreadable image is a missing frame
                yield Frame(i, 1000 * i / self.fps, image)

    def close(self) -> None:
        pass


@dataclass
class TimeGuard:
    """Lets only frames through whose time increases, and counts what it refused and what is missing."""

    max_gap_ms: float = 1000.0
    accepted: int = 0
    refused: int = 0  # invalid, repeated or out of order
    missing: int = 0  # gaps in the frame numbers
    pauses: int = 0  # longer than max_gap_ms
    reasons: dict[str, int] = field(default_factory=dict)
    _index: int = -1
    _t: float = -np.inf

    def check(self, frame: Frame) -> bool:
        reason = ""
        if not np.isfinite(frame.t_ms) or frame.t_ms < 0:
            reason = "invalid time"
        elif frame.t_ms == self._t:
            reason = "repeated time"
        elif frame.t_ms < self._t or frame.index <= self._index:
            reason = "out of order"
        if reason:
            self.refused += 1
            self.reasons[reason] = self.reasons.get(reason, 0) + 1
            return False
        self.missing += frame.index - self._index - 1
        self.pauses += bool(frame.t_ms - self._t > self.max_gap_ms and self.accepted)
        self.accepted += 1
        self._index, self._t = frame.index, frame.t_ms
        return True


def scale_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """Smaller copy with the same aspect ratio. Images are never enlarged."""
    h, w = image.shape[:2]
    if w <= width:
        return image
    return cv2.resize(image, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
