"""Shared GUI and offline processing. Input is unmirrored BGR."""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort

ASSETS = {
    "pose.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    ),
    "small.onnx": (
        "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
        "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58",
    ),
}
CACHE = Path(__file__).parent / ".weights"
vision = mp.tasks.vision


def checked(name: str) -> Path:
    p = CACHE / name
    if hashlib.sha256(p.read_bytes()).hexdigest() != ASSETS[name][1]:
        raise ValueError(f"Invalid digest for {name}")
    return p


@contextmanager
def capture(source):
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise OSError("Cannot open video or camera")
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        yield cap
    finally:
        cap.release()


def adjust(frame: np.ndarray, b=1.0, c=1.0, low=False, mask=False) -> np.ndarray:
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or not frame.size
        or frame.dtype != np.uint8
    ):
        raise ValueError("Expected uint8 HWC BGR")
    out = np.clip(frame.astype(np.float32) * c + (b - 1) * 100, 0, 255)
    if low:
        out *= 0.3
    if mask:
        h, w = out.shape[:2]
        out[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 0
    return out.astype(np.uint8)


def sample(points, depth: np.ndarray) -> dict:
    if depth.ndim != 2 or not depth.size or not np.isfinite(depth).all():
        raise ValueError("Invalid depth")
    h, w = depth.shape
    return {
        i: (p.x * w, p.y * h, float(depth[int(p.y * h), int(p.x * w)]))
        for i, p in enumerate(points)
        if 0 <= p.x < 1
        and 0 <= p.y < 1
        and (p.visibility is None or p.visibility >= 0.5)
    }


def gestures(p: dict, width: int) -> list[str]:
    # Scale historical pixel thresholds to the original 480 px target.
    k = width / 480
    found = []
    if {11, 12, 15, 16} <= p.keys():
        a, b, l, r = (p[i] for i in (11, 12, 15, 16))
        if l[1] < a[1] and r[1] < b[1]:
            found.append("Hands Up")
        if (
            l[0] > a[0] + 40 * k
            and r[0] < b[0] - 40 * k
            and max(abs(l[1] - a[1]), abs(r[1] - b[1])) < 20 * k
        ):
            found.append("T-Pose")
    if {15, 16, 23, 24} <= p.keys() and all(
        abs(p[i][j] - p[i + 8][j]) < 30 * k for i in (15, 16) for j in (0, 1)
    ):
        found.append("Hands on Hips")
    for i, direction, label in [(11, 1, "Left Point"), (12, -1, "Right Point")]:
        if {i, i + 2, i + 4} <= p.keys():
            a, e, t = (p[j] for j in (i, i + 2, i + 4))
            if (
                min(direction * (t[0] - e[0]), direction * (e[0] - a[0])) > 30 * k
                and abs(t[1] - a[1]) < 40 * k
            ):
                found.append(label)
    return found


def pose_model():
    return vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(checked("pose.task"))
            ),
            running_mode=vision.RunningMode.VIDEO,
        )
    )


def detect(model, rgb, timestamp):
    result = model.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp
    )
    return result.pose_landmarks[0] if result.pose_landmarks else []


def draw(frame, points):
    for edge in vision.PoseLandmarksConnections.POSE_LANDMARKS:
        if edge.start in points and edge.end in points:
            a, b = [tuple(map(int, points[i][:2])) for i in (edge.start, edge.end)]
            cv2.line(frame, a, b, (0, 128, 255), 1)
            cv2.circle(frame, b, 2, (0, 255, 0), -1)


class Pipeline:
    def __init__(self, device="cpu"):
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[
            device
        ]
        if provider not in ort.get_available_providers():
            raise RuntimeError("Unavailable provider")
        self.depth = ort.InferenceSession(
            str(checked("small.onnx")), providers=[provider]
        )
        if self.depth.get_providers()[0] != provider:
            raise RuntimeError("Provider fallback")
        self.sift = cv2.SIFT_create()
        self.pose = pose_model()

    def process(self, frame, timestamp: int):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC) / 255.0
        tensor = (
            ((resized - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
            .transpose(2, 0, 1)[None]
            .astype(np.float32)
        )
        feed = {self.depth.get_inputs()[0].name: tensor}
        start = perf_counter()
        landmarks = detect(self.pose, rgb, timestamp)
        raw = self.depth.run(None, feed)[0].squeeze()
        ms = (perf_counter() - start) * 1000
        if raw.shape != (256, 256):
            raise ValueError("Unexpected MiDaS output")
        depth = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC)
        points = sample(landmarks, depth)
        features = self.sift.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        return points, gestures(points, w), depth, features, ms
