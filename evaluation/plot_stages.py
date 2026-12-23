"""Figure for the README: hands cut out of development photos, before and after the program, with one failure.

python evaluation/plot_stages.py --data DIR

Fixed rule: the first development photo (by name) in which the hand is wide enough. For the last column the first
photo of another sign that is wrongly taken for a gesture. Only the hand is cut out. Photos with part of a face behind the hand are left out by hand (SKIP).
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import cv2
import matplotlib as mpl
import numpy as np
from photos import ROOT, disturb, is_development

from perception.config import Config
from perception.gestures import FINGERS, NONE, UNKNOWN, recognise
from perception.inference import HandTracker

mpl.use("Agg")
import matplotlib.pyplot as plt

COLUMNS = [
    ("one", "clean", "One finger"),
    ("peace", "dark", "Darkness, simulated"),
    ("palm", "covered", "Covered, simulated"),
    ("rock", "clean", "Other sign, refused"),
    ("three", "clean", "Other sign, failure"),
]
SKIP = ("107256c5",)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    conf = json.loads((ROOT / "evaluation" / "photos.json").read_text(encoding="utf-8"))
    rows = json.loads((a.data / "annotations.json").read_text(encoding="utf-8"))
    rows = {k: v for k, v in sorted(rows.items()) if is_development(v["user"], conf["development_share"])}
    config = Config.load(ROOT / "configs" / "default.json")
    hands = HandTracker(config.inference, still=True)
    fig, axes = plt.subplots(2, len(COLUMNS), figsize=(12, 5.4), layout="constrained")
    for (kind, case, title), (top, bottom) in zip(COLUMNS, axes.T):
        for name, r in rows.items():
            if r["class"] != kind or name.startswith(SKIP):
                continue
            image = cv2.imread(str(a.data / "images" / f"{name}.jpg"))
            h, w = image.shape[:2]
            x, y, bw, bh = r["bboxes"][r["labels"].index(kind)]
            if bw * w < 70:
                continue
            box = (round(x * w), round(y * h), round((x + bw) * w), round((y + bh) * h))
            shown = disturb(
                image, conf["cases"][case], np.random.default_rng(zlib.crc32(f"{name}{case}".encode())), box
            )
            hand = hands.detect(shown, 0)
            reading = recognise(hand, config.gesture, w / h)
            named = reading.label not in (NONE, UNKNOWN)
            if named == title.endswith("refused") or (hand is None and not title.endswith("refused")):
                continue
            break
        x0, y0, x1, y1 = box
        for ax in (top, bottom):
            ax.imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), interpolation="bicubic")
            ax.set(xlim=(x0 - 3, x1 + 3), ylim=(y1 + 3, y0 - 3), xticks=[], yticks=[])
        top.set_title(title, fontsize=11)
        if hand is not None:
            p = hand.points[:, :2] * (w, h)
            for bones in FINGERS.values():
                bottom.plot(*p[[0, *bones]].T, color="#ff9a28", lw=2)
            bottom.plot(*p.T, "o", color="#3fc060", ms=4)
        bottom.set_xlabel(
            f"{reading.label}, confidence {reading.confidence:.2f}" if named else f"{reading.label}: no gesture",
            fontsize=11,
        )
        print(title, name, kind, reading.label, round(reading.confidence, 2))
    axes[0, 0].set_ylabel("Input", fontsize=11)
    axes[1, 0].set_ylabel("Landmarks and result", fontsize=11)
    hands.close()
    fig.savefig(ROOT / "docs" / "stages.png", dpi=120)


if __name__ == "__main__":
    main()
