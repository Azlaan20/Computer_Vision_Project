"""Computing time of the complete chain on moving photos, with decoding, relative depth, feature matching and drawing.

python evaluation/timing.py --data DIR --out evaluation/results/timing.json      (alone on the computer)
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
from photos import ROOT
from sequences import FPS, choose, clip

from perception.capture import VideoSource
from perception.chain import Chain
from perception.config import Config
from perception.inference import DepthEstimator, HandTracker
from perception.overlay import draw

SIZE = (640, 480)  # the usual size of a webcam picture
WARM_UP = 30


def write_video(data: Path, path: Path, frames: int) -> None:
    """Development photos as a motion JPEG recording. The portrait photos stand in front of a grey background."""
    conf = json.loads((ROOT / "evaluation" / "photos.json").read_text(encoding="utf-8"))
    rows = json.loads((data / "annotations.json").read_text(encoding="utf-8"))
    video, count = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE), 0
    for number, names, _ in choose(rows, conf, "development", 60):
        photos = [cv2.imread(str(data / "images" / f"{n}.jpg")) for n in names]
        for image, _ in clip(photos, False, np.random.default_rng(number)):
            if count == frames:
                video.release()
                return
            small = cv2.resize(image, (360, 480), interpolation=cv2.INTER_AREA)
            frame = np.full((SIZE[1], SIZE[0], 3), 128, np.uint8)
            frame[:, 140:500] = small
            video.write(frame)
            count += 1
    video.release()


def measure(path: Path, config: Config) -> dict:
    source = VideoSource(path)
    hands = HandTracker(config.inference)
    chain = Chain(hands, DepthEstimator() if config.inference.depth_every else None, config)
    ms: dict[str, list[float]] = {}
    frames, k, start = source.frames(), 0, perf_counter()
    while True:
        t0 = perf_counter()
        f = next(frames, None)
        if f is None:
            break
        t1 = perf_counter()
        r = chain.process(f)
        t2 = perf_counter()
        if r is None:
            continue
        draw(r, config.view, "replay")
        t3 = perf_counter()
        k += 1
        if k == WARM_UP:  # the first frames load the models
            start = t3
        if k > WARM_UP:
            row = {**r.ms, "decode": 1e3 * (t1 - t0), "draw": 1e3 * (t3 - t2), "end_to_end": 1e3 * (t3 - t0)}
            for name, v in row.items():
                ms.setdefault(name, []).append(v)
    seconds = perf_counter() - start
    hands.close()
    source.close()
    total = np.array(ms["end_to_end"])
    return {
        "frames": len(total),
        "ms": {k: {f"p{q}": float(np.percentile(v, q)) for q in (50, 95, 99, 100)} for k, v in ms.items()},
        "throughput_fps": len(total) / seconds,
        "over_33ms": float(np.mean(total > 1000 / 30)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=930)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    config = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    hand_only = {**config, "inference": {**config.get("inference", {}), "depth_every": 0, "match_every": 0}}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.avi"
        write_video(a.data, path, a.frames)
        res: dict = {}
        for name, values in (("hand_only", hand_only), ("complete", config)):
            other = Path(folder) / f"{name}.json"
            other.write_text(json.dumps(values), encoding="utf-8")
            res[name] = measure(path, Config.load(other))
    memory = psutil.Process().memory_info()
    res["peak_memory_mb"] = getattr(memory, "peak_wset", memory.rss) / 1e6
    res["system"] = {
        "processor": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "gpu": "not used",
        "system": platform.platform(),
        "python": platform.python_version(),
        "resolution": SIZE,
        "recording_fps": FPS,
        **{p: version(p) for p in ("mediapipe", "onnxruntime", "opencv-contrib-python", "numpy")},
    }
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", newline="\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
