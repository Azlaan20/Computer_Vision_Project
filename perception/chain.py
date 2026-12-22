"""The complete chain for one source. It works with any model that fulfils the interfaces of ``inference``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .capture import Frame, Source, TimeGuard, check_image, scale_to_width
from .config import Config
from .features import FeatureMatcher, Matches
from .gestures import Hand, Reading, recognise
from .inference import DepthModel, HandModel
from .temporal import Stabiliser, Stable


@dataclass(frozen=True)
class Result:
    frame: Frame  # scaled image
    hand: Hand | None
    reading: Reading  # this frame alone
    stable: Stable  # after the temporal step
    depth: np.ndarray | None  # of the last frame on which it was calculated
    hand_nearness: float | None  # relative depth at the hand, 0 far, 1 near, only meaningful within one image
    matches: Matches | None
    ms: dict[str, float]


class Chain:
    def __init__(self, hands: HandModel, depth: DepthModel | None = None, config: Config | None = None) -> None:
        self.config = config or Config()
        self.hands, self.depth_model = hands, depth
        self.guard = TimeGuard(self.config.temporal.timeout_ms)
        self.stabiliser = Stabiliser(self.config.temporal)
        self.matcher = FeatureMatcher()
        self._depth: np.ndarray | None = None

    def process(self, frame: Frame) -> Result | None:
        """None for a frame whose time stamp is refused."""
        check_image(frame.image)
        if not self.guard.check(frame):
            return None
        c, ms = self.config, {}
        start = last = perf_counter()

        def lap(name: str) -> None:
            nonlocal last
            now = perf_counter()
            ms[name], last = 1000 * (now - last), now

        image = scale_to_width(frame.image, c.inference.width)
        aspect = image.shape[1] / image.shape[0]
        lap("scale")
        hand = self.hands.detect(image, frame.t_ms)
        lap("hand")
        reading = recognise(hand, c.gesture, aspect)
        stable = self.stabiliser.update(frame.t_ms, reading)
        lap("gesture")
        n = c.inference.depth_every
        if self.depth_model and n and (self._depth is None or frame.index % n == 0):
            self._depth = self.depth_model.estimate(image)
        lap("depth")
        m = c.inference.match_every
        matches = self.matcher.update(image) if m and frame.index % m == 0 else None
        lap("features")
        ms["total"] = 1000 * (perf_counter() - start)
        near = None
        if hand is not None and self._depth is not None:
            x, y = np.median(hand.points[:, :2], axis=0)
            h, w = self._depth.shape
            near = float(self._depth[min(max(int(y * h), 0), h - 1), min(max(int(x * w), 0), w - 1)])
        return Result(replace(frame, image=image), hand, reading, stable, self._depth, near, matches, ms)

    def run(self, source: Source) -> Iterator[Result]:
        """Closes the source and the hand model at the end, also after an error."""
        with closing(source), closing(self.hands):
            for frame in source.frames():
                result = self.process(frame)
                if result is not None:
                    yield result
