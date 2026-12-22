"""Run the chain.

python -m perception --camera 0                          webcam with a window, q ends it
python -m perception --video clip.avi --out run.jsonl    replay of a recording, one line per frame
python -m perception --images folder --fps 30 --save out.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .capture import CameraSource, CaptureError, ImageSource, VideoSource
from .chain import Chain, Result
from .config import Config
from .inference import DepthEstimator, HandTracker, ModelError
from .overlay import draw


def record(r: Result, timing: bool = False) -> dict:
    """Plain values without images. Without timing two runs give the same file."""
    d = {
        "index": r.frame.index,
        "t_ms": round(r.frame.t_ms, 3),
        "hand": None if r.hand is None else {"score": round(r.hand.score, 4), "side": r.hand.side},
        "label": r.reading.label,
        "confidence": round(r.reading.confidence, 4),
        "reason": r.reading.reason,
        "stable": r.stable.label,
        "state": r.stable.state,
        "matches": None if r.matches is None else [len(r.matches.pairs), int(r.matches.inliers.sum())],
    }
    return {**d, "ms": {k: round(v, 2) for k, v in r.ms.items()}} if timing else d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int)
    src.add_argument("--video", type=Path)
    src.add_argument("--images", type=Path)
    ap.add_argument("--fps", type=float, help="frame rate of images, or of a video without a valid one")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--out", type=Path, help="JSON lines, one per frame")
    ap.add_argument("--save", type=Path, help="video with the drawing (.mp4 or .avi)")
    ap.add_argument("--timing", action="store_true", help="add the times to the JSON lines")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args(argv)
    lines, writer = [], None
    window = a.camera is not None and not a.no_window
    try:
        config = Config.load(a.config)
        if a.camera is not None:
            source: CameraSource | VideoSource | ImageSource = CameraSource(a.camera)
        elif a.video:
            source = VideoSource(a.video, a.fps)
        else:
            source = ImageSource(a.images, a.fps or 30.0)
        chain = Chain(HandTracker(config.inference), None if a.no_depth else DepthEstimator(), config)
        for r in chain.run(source):
            lines.append(record(r, a.timing))
            if window or a.save:
                image = draw(r, config.view, "live" if source.live else f"replay of {source.name}")
                if a.save:
                    if writer is None:
                        code = "mp4v" if a.save.suffix == ".mp4" else "MJPG"
                        size = (image.shape[1], image.shape[0])
                        fps = getattr(source, "fps", 15.0)
                        writer = cv2.VideoWriter(str(a.save), cv2.VideoWriter_fourcc(*code), fps, size)
                    writer.write(image)
                if window:
                    cv2.imshow("perception", image)
                    if cv2.waitKey(1) & 255 == ord("q"):
                        break
    except (CaptureError, ModelError, ValueError) as e:
        print(f"error: {e}")
        return 1
    finally:
        if writer is not None:
            writer.release()
        if window:
            cv2.destroyAllWindows()
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8", newline="\n")
    g = chain.guard
    print(f"{g.accepted} frames, {g.refused} refused, {g.missing} missing, {g.pauses} long pauses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
