"""All parameters in one place. A JSON file may change any of them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Inference:
    width: int = 640  # px, wider frames are scaled down before inference
    min_detection: float = 0.5  # palm detector
    min_presence: float = 0.5  # below this the tracker searches the hand again
    min_tracking: float = 0.5
    follow: bool = False  # True: follow the hand from frame to frame. Faster, but an old finger position can stick
    section: float = 0.6  # size of the enlarged sections that are searched when the whole image shows no hand, 1 = off
    dark: float = 70.0  # images with a lower mean brightness (0 to 255) are brightened before the search, 0 = off
    depth_every: int = 5  # relative depth on every n-th frame, 0 switches it off
    match_every: int = 1  # feature matching with the previous frame, 0 switches it off


@dataclass(frozen=True)
class Gesture:
    straight: float = 0.35  # bend of a finger that counts as half extended, 0 straight, 1 folded
    softness: float = 0.08  # width of the transition
    min_confidence: float = 0.5  # weaker gestures become "unknown"
    min_hand_score: float = 0.5  # weaker hands are ignored
    min_hand_size: float = 0.02  # palm length over image height, smaller hands are ignored
    pinch: float = 0.25  # thumb and index tip closer than this (palm lengths): an OK sign, not an open hand. 0 = off
    max_outside: int = 3  # landmarks outside the image that are accepted. More means the hand is cut off


@dataclass(frozen=True)
class Temporal:
    window_ms: float = 200.0  # votes older than this are dropped
    enter: float = 0.6  # share of the votes that switches a gesture on
    leave: float = 0.4  # and below which it is switched off
    min_votes: int = 3
    hold_ms: float = 250.0  # a gesture survives this long without a visible hand
    timeout_ms: float = 1000.0  # after a longer pause between two frames everything is forgotten


@dataclass(frozen=True)
class View:
    landmarks: bool = True
    labels: bool = True
    depth: bool = True
    matches: bool = True
    timing: bool = True


@dataclass(frozen=True)
class Config:
    inference: Inference = field(default_factory=Inference)
    gesture: Gesture = field(default_factory=Gesture)
    temporal: Temporal = field(default_factory=Temporal)
    view: View = field(default_factory=View)

    def __post_init__(self) -> None:
        i, g, t = self.inference, self.gesture, self.temporal
        shares = (i.min_detection, i.min_presence, i.min_tracking, g.min_confidence, g.min_hand_score, t.enter, t.leave)
        if not all(0 <= x <= 1 for x in shares):
            raise ValueError("scores and shares must be between 0 and 1")
        if t.leave > t.enter:
            raise ValueError("leave must not be larger than enter")
        if not 0.3 <= i.section <= 1 or not 0 <= i.dark <= 255:
            raise ValueError("section must be between 0.3 and 1, dark between 0 and 255")
        if min(i.width, t.min_votes) < 1 or min(i.depth_every, i.match_every) < 0:
            raise ValueError("width and min_votes must be positive, intervals must not be negative")
        if min(t.window_ms, t.timeout_ms, g.softness) <= 0 or t.hold_ms < 0:
            raise ValueError("times and softness must be positive")

    @staticmethod
    def load(path: Path | None) -> Config:
        data = json.loads(path.read_text(encoding="utf-8")) if path else {}
        parts: dict[str, Any] = {"inference": Inference, "gesture": Gesture, "temporal": Temporal, "view": View}
        if unknown := set(data) - set(parts):
            raise ValueError(f"unknown section: {sorted(unknown)}")
        for name, kind in parts.items():
            if unknown := set(data.get(name, {})) - {f.name for f in fields(kind)}:
                raise ValueError(f"unknown parameter in {name}: {sorted(unknown)}")
        return Config(**{name: kind(**data.get(name, {})) for name, kind in parts.items()})
