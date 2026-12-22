"""Does the temporal step help? Clips made from labelled photos, because a photo alone says nothing about time.

    python evaluation/sequences.py --data DIR --split development --out out/sequences_development.json

One clip: 1 s without a gesture, 1.5 s with gesture A, 1.5 s with gesture B and 1 s without one, at 30 fps. Every part
shows one photo that slowly shifts, turns and changes its size. The photo is real, the movement is simulated. In the
case "disturbed", short bursts of darkness, blur or a covered hand hide the hand. A clip uses one split only.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from photos import ROOT, disturb, is_development

from perception.config import Config
from perception.gestures import recognise
from perception.inference import HandTracker
from perception.temporal import Stabiliser

FPS, SIZE = 30, (384, 512)
PARTS = ((30, None), (45, 0), (45, 1), (30, None))  # frames, number of the gesture
GESTURES = ("one finger", "two fingers", "open hand", "fist")


def move(image: np.ndarray, k: int, phase: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Slow movement of the camera and sensor noise."""
    h, w = image.shape[:2]
    t = k / FPS
    angle, zoom = 4 * np.sin(2 * t + phase[0]), 1.06 + 0.04 * np.sin(1.5 * t + phase[1])
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, zoom * min(SIZE[0] / w, SIZE[1] / h))
    m[:, 2] += (SIZE[0] - w) / 2 + 8 * np.sin(3 * t + phase[2]), (SIZE[1] - h) / 2 + 8 * np.sin(2.5 * t + phase[3])
    out = cv2.warpAffine(image, m, SIZE, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out + rng.normal(0, 3, out.shape), 0, 255).astype(np.uint8)


def clip(photos: list[np.ndarray], disturbed: bool, rng: np.random.Generator):
    """Yields the image and the true gesture number of every frame. photos: background, A, B."""
    total = sum(n for n, _ in PARTS)
    burst = np.zeros(total, int)
    if disturbed:
        for start in rng.integers(10, total - 10, 6):
            burst[start : start + rng.integers(2, 6)] = rng.integers(1, 4)
    k = 0
    for n, which in PARTS:
        image, phase = photos[0 if which is None else which + 1], rng.uniform(0, 6, 4)
        for _ in range(n):
            f = move(image, k, phase, rng)
            if burst[k] == 1:
                f = disturb(f, {"light": 0.08, "noise": 6}, rng, (0, 0, 0, 0))
            elif burst[k] == 2:
                f = cv2.blur(f, (31, 31))
            elif burst[k] == 3:
                f[SIZE[1] // 4 : 3 * SIZE[1] // 4] = 128
            yield f, which
            k += 1


def measure(output: list[str], truth: list[str | None]) -> dict:
    """What a user would notice. The first 10 frames of a part are not scored as errors, they are the reaction time."""
    right = scored = false = none = changes = 0
    delay, missed, start = [], 0, 0
    for n, _ in PARTS:
        part, want = output[start : start + n], truth[start]
        shown = [x if x in GESTURES else None for x in part]
        changes += sum(a != b for a, b in zip(shown[10:], shown[11:]))
        if want is None:
            none += n - 10
            false += sum(x is not None for x in shown[10:])
        else:
            scored += n - 10
            right += sum(x == want for x in shown[10:])
            hit = next((i for i, x in enumerate(shown) if x == want), None)
            if hit is None:
                missed += 1
            else:
                delay.append(1000 * hit / FPS)
        start += n
    return {"right": right, "gesture_frames": scored, "false": false, "empty_frames": none, "changes": changes,
            "missed": missed, "delay_ms": delay}  # fmt: skip


def run(job) -> list[dict]:
    clips, disturbed, data = job
    cv2.setNumThreads(1)
    config, out = Config.load(ROOT / "configs" / "default.json"), []
    for number, names, labels in clips:
        rng = np.random.default_rng([number, int(disturbed)])
        photos = [cv2.imread(str(data / "images" / f"{n}.jpg")) for n in names]
        hands, stabiliser = HandTracker(config.inference), Stabiliser(config.temporal)
        plain, stable, truth = [], [], []
        for k, (image, which) in enumerate(clip(photos, disturbed, rng)):
            t = 1000 * k / FPS
            r = recognise(hands.detect(image, t), config.gesture, SIZE[0] / SIZE[1])
            plain.append(r.label)
            stable.append(stabiliser.update(t, r).label)
            truth.append(None if which is None else labels[which])
        hands.close()
        out.append({"single_frame": measure(plain, truth), "stabilised": measure(stable, truth)})
    return out


def pooled(rows: list[dict]) -> dict:
    add = lambda k: sum(r[k] for r in rows)  # noqa: E731
    delay = [d for r in rows for d in r["delay_ms"]]
    minutes = (add("gesture_frames") + add("empty_frames")) / FPS / 60
    share = np.array([r["right"] / r["gesture_frames"] for r in rows])
    boot = np.random.default_rng(0).choice(share, (2000, len(share))).mean(axis=1)
    return {
        "clips": len(rows),
        "right_share": float(share.mean()),
        "right_share_interval95": [float(q) for q in np.percentile(boot, [2.5, 97.5])],
        "false_share": add("false") / add("empty_frames"),
        "changes_per_minute": add("changes") / minutes,
        "gestures": 2 * len(rows),
        "missed": add("missed"),
        "delay_median_ms": float(np.median(delay)),
        "delay_p95_ms": float(np.percentile(delay, 95)),
    }


def choose(rows: dict, conf: dict, split: str, count: int) -> list:
    """Fixed random choice. The background photo is one in which the hand shows no gesture of the program."""
    use = {k: v for k, v in sorted(rows.items())
           if is_development(v["user"], conf["development_share"]) == (split == "development")}  # fmt: skip
    by = {g: [k for k, v in use.items() if conf["classes"].get(v["class"]) == g] for g in (*GESTURES, "other")}
    rng = np.random.default_rng(7)
    out = []
    for number in range(count):
        a, b = rng.choice(4, 2, replace=False)
        labels = [GESTURES[a], GESTURES[b]]
        out.append((number, [str(rng.choice(by[g])) for g in ("other", *labels)], labels))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", choices=["development", "heldout"], default="development")
    ap.add_argument("--clips", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    conf = json.loads((ROOT / "evaluation" / "photos.json").read_text(encoding="utf-8"))
    rows = json.loads((a.data / "annotations.json").read_text(encoding="utf-8"))
    clips, res = choose(rows, conf, a.split, a.clips), {"split": a.split, "fps": FPS, "cases": {}}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, disturbed in (("calm", False), ("disturbed", True)):
            parts = ex.map(run, [(clips[k :: a.workers], disturbed, a.data) for k in range(a.workers)])
            out = [r for p in parts for r in p]
            res["cases"][name] = {k: pooled([r[k] for r in out]) for k in ("single_frame", "stabilised")}
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", newline="\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
