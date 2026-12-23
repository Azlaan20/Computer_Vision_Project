"""Data for the demo page: hand landmarks and results of eleven clips from development data. No picture is copied.

python evaluation/build_demo.py --data DIR      calculates the six clips from photos and site/still.jpg
python evaluation/build_demo.py --videos DIR    calculates the five recorded videos
python evaluation/build_demo.py --check         repeats all gesture decisions of the page from its landmarks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from photos import ROOT
from sequences import FPS, SIZE, choose, clip, measure
from videos import measure as measure_video

from perception.capture import Frame, VideoSource, scale_to_width
from perception.chain import Chain
from perception.config import Config, View
from perception.gestures import Hand, recognise
from perception.inference import DepthEstimator, HandTracker
from perception.overlay import draw
from perception.temporal import Stabiliser

SITE = ROOT / "site"
CLIPS = 24


def decide(frames: list[dict], config: Config, fps: float = FPS, size=SIZE) -> tuple[list, list]:
    stabiliser, plain, stable = Stabiliser(config.temporal), [], []
    for k, f in enumerate(frames):
        hand = None if f["p"] is None else Hand(np.array(f["p"], float).reshape(21, 3) / 1000, f["s"])
        r = recognise(hand, config.gesture, size[0] / size[1])
        s = stabiliser.update(1000 * k / fps, r)
        plain.append([r.label, round(r.confidence, 2), r.reason])
        stable.append([s.label, s.state])
    return plain, stable


def build(data: Path) -> None:
    config = Config.load(ROOT / "configs" / "default.json")
    conf = json.loads((ROOT / "evaluation" / "photos.json").read_text(encoding="utf-8"))
    rows = json.loads((data / "annotations.json").read_text(encoding="utf-8"))
    out = []
    for number, names, labels in choose(rows, conf, "development", CLIPS):
        photos = [cv2.imread(str(data / "images" / f"{n}.jpg")) for n in names]
        disturbed = number % 2 == 1
        rng = np.random.default_rng([number, int(disturbed)])
        hands, frames, truth = HandTracker(config.inference), [], []
        for k, (image, which) in enumerate(clip(photos, disturbed, rng)):
            h = hands.detect(image, 1000 * k / FPS)
            p = None if h is None else np.round(1000 * h.points).astype(int).ravel().tolist()
            frames.append({"p": p, "s": 0 if h is None else round(h.score, 3)})
            truth.append(None if which is None else labels[which])
        hands.close()
        plain, stable = decide(frames, config)
        out.append({"number": number, "disturbed": disturbed, "photos": names, "truth": truth, "frames": frames,
                    "plain": plain, "stable": stable,
                    "score": {"single_frame": measure([x[0] for x in plain], truth),
                              "stabilised": measure([x[0] for x in stable], truth)}})  # fmt: skip
    # Fixed rule for the choice: of the calm and of the disturbed clips the best, the middle and the worst one.
    pick = []
    for d in (False, True):
        part = [c for c in out if c["disturbed"] == d]
        part.sort(key=lambda c: (-c["score"]["stabilised"]["right"], c["number"]))
        pick += [(name, part[i]) for name, i in (("best", 0), ("middle", len(part) // 2), ("worst", -1))]
    res = {"fps": FPS, "size": SIZE, "clips": [{"rank": name, **c} for name, c in pick]}
    res["clips"] = [c for c in load()["clips"] if c.get("real")] + res["clips"]
    save(res)
    still(config)
    for name, c in pick:
        print(name, c["number"], c["disturbed"], c["score"])


def load() -> dict:
    return json.loads((SITE / "data.json").read_text(encoding="utf-8"))


def save(res: dict) -> None:
    (SITE / "data.json").write_text(json.dumps(res, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def build_videos(data: Path) -> None:
    """All five signs of the first person of the development part, so there is nothing to choose."""
    config = Config.load(ROOT / "configs" / "default.json")
    conf = json.loads((ROOT / "evaluation" / "videos.json").read_text(encoding="utf-8"))
    user, out = min(conf["development_users"]), []
    names = [n for n, v in conf["videos"].items() if v["user"] == user]
    for name in sorted(names, key=lambda n: conf["videos"][n]["class"]):
        v, hands, frames, times = conf["videos"][name], HandTracker(config.inference), [], []
        target = conf["targets"][str(v["class"])]
        for f in VideoSource(data / name).frames():
            image = scale_to_width(f.image, config.inference.width)
            h = hands.detect(image, f.t_ms)
            p = None if h is None else np.round(1000 * h.points).astype(int).ravel().tolist()
            frames.append({"p": p, "s": 0 if h is None else round(h.score, 3)})
            times.append(f.t_ms)
        hands.close()
        sign = target or ("other sign B" if v["class"] == 25 else "other sign A")
        size, fps = [image.shape[1], image.shape[0]], round(1000 / float(np.median(np.diff(times))), 2)
        plain, stable = decide(frames, config, fps, size)
        score = {}
        for how, found in (("single_frame", plain), ("stabilised", stable)):
            m = measure_video([x[0] for x in found], v["start"], v["end"], target, fps)
            score[how] = {"right": m["right"], "gesture_frames": m["held"], "changes": m["changes"]}
        out.append({"real": True, "name": name, "sign": sign, "fps": fps, "size": size,
                    "held": [v["start"], v["end"]], "truth": [target] * len(frames), "frames": frames,
                    "plain": plain, "stable": stable, "score": score})  # fmt: skip
        print(name, target, fps, size, len(frames), score)
    res = load()
    save(res | {"clips": out + [c for c in res["clips"] if not c.get("real")]})


def still(config: Config) -> None:
    """Relative depth and feature matching on a photo of a motor test setup and its shifted copy."""
    image = cv2.imread(str(ROOT / "evaluation" / "still_source.jpg"))
    moved = cv2.warpAffine(image, np.float32([[1, 0, 9], [0, 1, 5]]), (640, 480), borderMode=cv2.BORDER_REFLECT)
    hands = HandTracker(config.inference)
    chain = Chain(hands, DepthEstimator(), config)
    chain.process(Frame(0, 0.0, image))
    r = chain.process(Frame(1, 33.0, moved))
    if r is None or r.matches is None:
        raise RuntimeError("the still gave no result")
    shift = np.median(r.matches.pairs[r.matches.inliers][:, 2:] - r.matches.pairs[r.matches.inliers][:, :2], axis=0)
    print("matches", len(r.matches.pairs), "inliers", int(r.matches.inliers.sum()), "median shift", shift)
    cv2.imwrite(str(SITE / "still.jpg"), draw(r, View(labels=False, timing=False), "still, shifted by 9 and 5 px"))
    hands.close()


def check() -> int:
    data, config = load(), Config()
    wrong = 0
    for c in data["clips"]:
        plain, stable = decide(c["frames"], config, c.get("fps", FPS), c.get("size", SIZE))
        wrong += sum(a != b for a, b in zip([*plain, *stable], [*c["plain"], *c["stable"]]))
    frames = sum(len(c["frames"]) for c in data["clips"])
    print(f"{frames} frames of {len(data['clips'])} clips, {wrong} decisions differ from the page")
    return 1 if wrong else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--videos", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(check())
    if a.data is None and a.videos is None:
        ap.error("--data, --videos or --check is needed")
    if a.data:
        build(a.data)
    if a.videos:
        build_videos(a.videos)
