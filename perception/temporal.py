"""Temporal stabilisation: a gesture is reported after enough votes and not dropped after one bad frame.

The price is time. ``delay`` in the evaluation measures it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .config import Temporal as Settings
from .gestures import NONE, UNKNOWN, Reading


@dataclass(frozen=True)
class Stable:
    label: str
    share: float  # share of the votes for the label
    state: str  # "idle", "building", "stable", "held" (no usable hand, old gesture kept) or "reset"
    changed: bool


class Stabiliser:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or Settings()
        self._votes: deque[tuple[float, str, float]] = deque()
        self.label = NONE
        self._t: float | None = None
        self._seen = -1e18  # last time with a usable hand

    def reset(self) -> None:
        self._votes.clear()
        self.label, self._t, self._seen = NONE, None, -1e18

    def update(self, t_ms: float, reading: Reading) -> Stable:
        s, before, state = self.s, self.label, ""
        if self._t is not None:
            if t_ms <= self._t:
                raise ValueError("time must increase")
            if t_ms - self._t > s.timeout_ms:
                self.reset()
                state = "reset"
        self._t = t_ms
        if reading.label == NONE:
            # Hidden hand: no vote. The gesture is held for a short time and then ends.
            if self.label != NONE and t_ms - self._seen <= s.hold_ms:
                return Stable(self.label, self._share(self.label), "held", False)
            self._votes.clear()
            self.label = NONE
            return Stable(NONE, 0.0, state or "idle", before != NONE)
        self._seen = t_ms
        self._votes.append((t_ms, reading.label, reading.confidence))
        while self._votes and t_ms - self._votes[0][0] > s.window_ms:
            self._votes.popleft()
        names = {label for _, label, _ in self._votes if label != UNKNOWN}
        best = max(sorted(names), key=self._share, default=NONE)
        if best != self.label and len(self._votes) >= s.min_votes and self._share(best) >= s.enter:
            self.label = best
        elif self.label != NONE and self._share(self.label) < s.leave:
            self.label = NONE
        if not state:
            state = "stable" if self.label != NONE else "building" if names else "idle"
        return Stable(self.label, self._share(self.label), state, self.label != before)

    def _share(self, label: str) -> float:
        """Every frame has one vote. Confidence decides in the step before whether a frame may vote for a gesture."""
        return sum(name == label for _, name, _ in self._votes) / len(self._votes) if self._votes else 0.0
