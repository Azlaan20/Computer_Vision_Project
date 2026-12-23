"""Score the gesture chain on recorded videos of people who perform a gesture once per clip.

    python evaluation/videos.py --data DIR --split development --out out/videos_development.json
    python evaluation/videos.py --data DIR --split heldout --out evaluation/results/videos_heldout.json

DIR holds the videos, see evaluation/videos.json. Definitions: docs/PROTOCOL_VIDEOS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from photos import ROOT

from perception.capture import VideoSource, scale_to_width
from perception.config import Config
from perception.gestures import NONE, recognise
from perception.inference import HandTracker
from perception.temporal import Stabiliser

SHAPES = ("one finger", "two fingers", "open hand", "fist")
SETTLE = 5  # frames after the labelled start of the movement: the hand is still opening


def shown(labels: list[str]) -> list[str]:
    return [x if x in SHAPES else NONE for x in labels]


def measure(labels: list[str], start: int, end: int, target: str | None, fps: float) -> dict:
    """``start`` and ``end``: labelled frames of the gesture. ``target``: None if the program must name no gesture."""
    out = shown(labels)
    held = out[start + SETTLE : end]
    allowed = {target, NONE}
    row: dict = {
        "frames": len(out),
        "held": len(held),
        "right": sum(x == (target or NONE) for x in held),
        "wrong": sum(x not in allowed for x in held),
        "changes": sum(a != b for a, b in zip(held, held[1:])),
    }
    if target:
        hit = next((i for i, x in enumerate(out[start:end]) if x == target), None)
        row["delay_ms"] = None if hit is None else 1000 * hit / fps
    return row


def run(job) -> dict:
    path, user, kind, limits, target, settings = job
    cv2.setNumThreads(1)
    config = Config.load(settings)
    hands, stabiliser = HandTracker(config.inference), Stabiliser(config.temporal)
    single, stable, times = [], [], []
    for f in VideoSource(path).frames():
        image = scale_to_width(f.image, config.inference.width)
        r = recognise(hands.detect(image, f.t_ms), config.gesture, image.shape[1] / image.shape[0])
        single.append(r.label)
        stable.append(stabiliser.update(f.t_ms, r).label)
        times.append(f.t_ms)
    hands.close()
    fps = 1000 / float(np.median(np.diff(times)))
    return {"user": user, "class": kind, "target": target, "fps": round(fps, 2),
            "single_frame": measure(single, *limits, target, fps),
            "stabilised": measure(stable, *limits, target, fps)}  # fmt: skip


def pooled(rows: list[dict], how: str) -> dict:
    """Every clip counts the same. The interval draws whole people again."""
    known = [r for r in rows if r["target"]]
    other = [r for r in rows if not r["target"]]
    share = lambda part, k: [r[how][k] / r[how]["held"] for r in part]  # noqa: E731
    users = sorted({r["user"] for r in rows})
    rng = np.random.default_rng(0)

    def interval(part: list[dict], k: str) -> list[float]:
        by = [share([r for r in part if r["user"] == u], k) for u in users]
        draw = [np.mean([v for i in rng.integers(0, len(by), len(by)) for v in by[i]]) for _ in range(2000)]
        return [float(q) for q in np.percentile(draw, [2.5, 97.5])]

    delay = [r[how]["delay_ms"] for r in known if r[how]["delay_ms"] is not None]
    held = sum(r[how]["held"] / r["fps"] for r in rows)
    out = {
        "clips": len(rows),
        "people": len(users),
        "known_right_share": float(np.mean(share(known, "right"))),
        "known_right_interval95": interval(known, "right"),
        "known_wrong_share": float(np.mean(share(known, "wrong"))),
        "known_never_shown": sum(r[how]["delay_ms"] is None for r in known),
        "known_clips": len(known),
        "delay_median_ms": float(np.median(delay)) if delay else None,
        "delay_p95_ms": float(np.percentile(delay, 95)) if delay else None,
        "other_false_share": float(np.mean(share(other, "wrong"))),
        "other_false_interval95": interval(other, "wrong"),
        "other_clips_with_a_false_gesture": sum(r[how]["wrong"] > 0 for r in other),
        "other_clips": len(other),
        "changes_per_minute": 60 * sum(r[how]["changes"] for r in rows) / held,
        "by_class": {},
    }
    for c in sorted({r["class"] for r in rows}):
        part = [r for r in rows if r["class"] == c]
        out["by_class"][str(c)] = {"target": part[0]["target"], "right_share": float(np.mean(share(part, "right"))),
                                   "wrong_share": float(np.mean(share(part, "wrong")))}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", choices=["development", "heldout"], default="development")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    conf = json.loads((ROOT / "evaluation" / "videos.json").read_text(encoding="utf-8"))
    jobs = []
    for name, v in sorted(conf["videos"].items()):
        if (v["user"] in conf["development_users"]) != (a.split == "development"):
            continue
        path = a.data / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != v["sha256"]:
                raise SystemExit(f"{name} differs from the manifest")
        jobs.append((path, v["user"], v["class"], (v["start"], v["end"]), conf["targets"][str(v["class"])], a.config))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs))
    res = {"split": a.split, "config": a.config.name, **{h: pooled(rows, h) for h in ("single_frame", "stabilised")}}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res | {"clips": rows}, indent=1) + "\n", newline="\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
