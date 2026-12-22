"""Score the gesture rules on labelled photos (HaGRID), one photo at a time and without the temporal step.

    python evaluation/photos.py --data DIR --split development --out out/photos_development.json
    python evaluation/photos.py --data DIR --split heldout --out evaluation/results/photos_heldout.json

DIR holds annotations.json and the folder "images", see evaluation/get_photos.py. No person is in both splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.config import Config  # noqa: E402
from perception.gestures import recognise  # noqa: E402
from perception.inference import HandTracker  # noqa: E402

CLASSES = ("one finger", "two fingers", "open hand", "fist", "other")


def is_development(user: str, share: float) -> bool:
    """The split depends on the person only, so it stays the same when photos are added."""
    return int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) / 2**32 < share


def disturb(image: np.ndarray, kind: dict, rng: np.random.Generator, hand: tuple) -> np.ndarray:
    if "light" in kind:
        dark = image.astype(np.float32) * kind["light"] + rng.normal(0, kind["noise"], image.shape)
        return np.clip(dark, 0, 255).astype(np.uint8)
    if "cover" in kind:  # a grey bar over the lower part of the annotated hand
        x0, y0, x1, y1 = hand
        out = image.copy()
        out[max(0, round(y1 - kind["cover"] * (y1 - y0))) : max(0, y1), max(0, x0) : max(0, x1)] = 128
        return out
    return image


def output_class(label: str) -> str:
    return label if label in CLASSES[:4] else "other"


def confusion(rows: list[dict]) -> np.ndarray:
    m = np.zeros((5, 5), int)
    for r in rows:
        m[CLASSES.index(r["truth"]), CLASSES.index(output_class(r["label"]))] += 1
    return m


def rates(m: np.ndarray) -> dict:
    out = {}
    for i, name in enumerate(CLASSES):
        tp, found, real = int(m[i, i]), int(m[:, i].sum()), int(m[i].sum())
        out[name] = {
            "precision": tp / found if found else None,
            "recall": tp / real if real else None,
            "f1": 2 * tp / (found + real) if found + real else None,
            "photos": real,
        }
    return {"classes": out, "macro_f1": float(np.mean([v["f1"] or 0.0 for v in out.values()])),
            "accuracy": float(np.trace(m) / max(m.sum(), 1))}  # fmt: skip


def summary(rows: list[dict]) -> dict:
    m = confusion(rows)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["user"], []).append(r)
    people = np.array([confusion(v) for v in by.values()])
    pick = np.random.default_rng(0).integers(0, len(people), (2000, len(people)))
    boot = [rates(people[p].sum(axis=0))["macro_f1"] for p in pick]
    truth = [r for r in rows if r["truth"] != "other"]
    return {
        "photos": len(rows),
        "people": len(by),
        "confusion": m.tolist(),
        **rates(m),
        "macro_f1_interval95": [float(q) for q in np.percentile(boot, [2.5, 97.5])],
        "no_hand": sum(r["label"] == "none" for r in truth) / len(truth),
        "unknown": sum(r["label"] == "unknown" for r in truth) / len(truth),
        "other_hand": sum(r["elsewhere"] for r in rows) / len(rows),
    }


def score(job) -> list[dict]:
    items, case, data, conf, settings = job
    cv2.setNumThreads(1)
    config = Config.load(settings)
    hands, out = HandTracker(config.inference, still=True), []
    truth = {**conf["classes"], **conf["thumb_classes"]}
    for name, a in items:
        image = cv2.imread(str(data / "images" / f"{name}.jpg"))
        h, w = image.shape[:2]
        x, y, bw, bh = a["bboxes"][a["labels"].index(a["class"])]
        box = (round(x * w), round(y * h), round((x + bw) * w), round((y + bh) * h))
        rng = np.random.default_rng(zlib.crc32(f"{name}{case}".encode()))
        hand = hands.detect(disturb(image, conf["cases"][case], rng, box), 0)
        r = recognise(hand, config.gesture, w / h)
        far = False
        if hand is not None:
            cx, cy = np.median(hand.points[:, :2], axis=0)
            far = not (x - 0.02 <= cx <= x + bw + 0.02 and y - 0.02 <= cy <= y + bh + 0.02)
        out.append({"class": a["class"], "truth": truth[a["class"]], "user": a["user"], "label": r.label,
                    "confidence": round(r.confidence, 3), "elsewhere": far})  # fmt: skip
    hands.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", choices=["development", "heldout"], default="development")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    conf = json.loads((ROOT / "evaluation" / "photos.json").read_text(encoding="utf-8"))
    rows = json.loads((a.data / "annotations.json").read_text(encoding="utf-8"))
    share = conf["development_share"]
    items = [(k, v) for k, v in sorted(rows.items()) if is_development(v["user"], share) == (a.split == "development")]
    res: dict = {"split": a.split, "config": a.config.name, "classes": CLASSES, "cases": {}}
    with ProcessPoolExecutor(a.workers) as ex:
        for case in conf["cases"]:
            parts = ex.map(score, [(items[k :: a.workers], case, a.data, conf, a.config) for k in range(a.workers)])
            out = [r for p in parts for r in p]
            main_part = [r for r in out if r["class"] in conf["classes"]]
            res["cases"][case] = summary(main_part)
            res["cases"][case]["by_photo_class"] = {
                c: {
                    lab: sum(r["class"] == c and r["label"] == lab for r in out)
                    for lab in (*CLASSES[:4], "unknown", "none")
                }
                for c in (*conf["classes"], *conf["thumb_classes"])
            }
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", newline="\n", encoding="utf-8")
    for case, s in res["cases"].items():
        print(case, s["photos"], s["people"], "macro F1", round(s["macro_f1"], 3), s["macro_f1_interval95"])
        print({k: [round(v[x] or 0, 3) for x in ("precision", "recall", "f1")] for k, v in s["classes"].items()})
        print({k: round(s[k], 3) for k in ("no_hand", "unknown", "other_hand")}, s["by_photo_class"])


if __name__ == "__main__":
    main()
