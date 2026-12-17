"""Deterministic offline video smoke benchmark."""

import argparse
import json
import platform
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pipeline import ASSETS, Pipeline, adjust, capture, mp, ort


def fixture(path: Path, fps=15):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 360)
    )
    try:
        if not writer.isOpened():
            raise OSError("MJPG unavailable")
        for name in ["all_limbs", "gesture_detected"] * 3:
            frame = cv2.imread(f"pose_{name}.jpg")
            for b, c, mask in [
                (1, 1, False),
                (0.5, 1, False),
                (1.5, 1, False),
                (1, 0.7, False),
                (1, 1, True),
            ]:
                writer.write(adjust(frame[:, :640], b, c, mask=mask))
    finally:
        writer.release()


def stats(values):
    return dict(
        zip(
            ["mean", "median", "p95", "p99"],
            map(float, [np.mean(values), *np.percentile(values, [50, 95, 99])]),
        )
    )


def run(path: Path, device="cpu", warmup=5):
    if warmup < 0 or not path.is_file():
        raise ValueError("Check input and warmup")
    cv2.setRNGSeed(42)
    np.random.seed(42)
    t = perf_counter()
    with capture(str(path)) as cap:
        model = Pipeline(device)
        with closing(model.pose):
            init = perf_counter() - t
            expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not 0 < fps <= 1000:
                raise ValueError("Missing or unsupported frame rate")
            elapsed, inference = [], []
            i = hits = 0
            while True:
                t = perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                points, _labels, depth, _features, ms = model.process(
                    adjust(frame), round(i * 1000 / fps)
                )
                if (
                    depth.shape != frame.shape[:2]
                    or not np.isfinite(list(points.values())).all()
                ):
                    raise ValueError("Invalid prediction")
                if i >= warmup:
                    elapsed.append((perf_counter() - t) * 1000)
                    inference.append(ms)
                    hits += bool(points)
                i += 1
    if not elapsed:
        raise ValueError("No steady-state frames")
    return {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "device": device,
        "python": sys.version.split()[0],
        "versions": [mp.__version__, ort.__version__, cv2.__version__, np.__version__],
        "models": {k: v[1] for k, v in ASSETS.items()},
        "source_fps": fps,
        "initialization_s": init,
        "warmup": warmup,
        "processed": i,
        "measured": len(elapsed),
        "detected": hits,
        "missing": max(0, expected - i) if expected > 0 else None,
        "inference_ms": stats(inference),
        "pipeline_ms": stats(elapsed),
        "fps": 1000 / np.mean(elapsed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--fixture", action="store_true", help="Create new synthetic clip at input path"
    )
    parser.add_argument("--max-p95-ms", type=float)
    args = parser.parse_args()
    if args.fixture:
        if args.input.exists():
            parser.error("Fixture path exists")
        fixture(args.input)
    result = run(args.input, args.device, args.warmup)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(
        f"{result['measured']} measured, {result['detected']} poses, {result['fps']:.2f} FPS, pipeline p95 {result['pipeline_ms']['p95']:.1f} ms"
    )
    if (
        result["missing"]
        or (args.fixture and (result["processed"] != 30 or not result["detected"]))
        or (args.max_p95_ms and result["pipeline_ms"]["p95"] > args.max_p95_ms)
    ):
        raise SystemExit(1)
