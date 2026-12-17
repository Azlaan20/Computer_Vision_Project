"""Interactive coursework demonstrations."""

import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from pipeline import Pipeline, adjust, capture, detect, draw, pose_model, sample


def live(full: bool):
    captured = set()
    with capture(0) as cap:
        model = Pipeline() if full else None
        with closing(model.pose if full else pose_model()) as pose:
            try:
                if full:
                    cv2.namedWindow("Control", cv2.WINDOW_NORMAL)
                    for name in ("Brightness", "Contrast"):
                        cv2.createTrackbar(name, "Control", 50, 100, lambda _: None)
                low = mask = False
                stamp = -1
                while True:
                    start = time.perf_counter()
                    stamp = max(stamp + 1, int(start * 1000))
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    if full:
                        b, c = [
                            cv2.getTrackbarPos(name, "Control") / 50
                            for name in ("Brightness", "Contrast")
                        ]
                        frame = adjust(frame, b, c, low, mask)
                        points, labels, z, features, _ = model.process(frame, stamp)
                        frame = cv2.drawKeypoints(frame, features, None, (255, 0, 0))
                        draw(frame, points)
                        for i, label in {
                            0: "Nose",
                            11: "L-Shoulder",
                            12: "R-Shoulder",
                            13: "L-Elbow",
                            14: "R-Elbow",
                            15: "L-Wrist",
                            16: "R-Wrist",
                            23: "L-Hip",
                            24: "R-Hip",
                            25: "L-Knee",
                            26: "R-Knee",
                            27: "L-Ankle",
                            28: "R-Ankle",
                        }.items():
                            if i in points:
                                cv2.putText(
                                    frame,
                                    label,
                                    tuple(map(int, points[i][:2])),
                                    0,
                                    0.4,
                                    (255, 255, 255),
                                )
                        cv2.putText(
                            frame,
                            f"Visible joints {len(points)} SIFT {len(features)}",
                            (10, 45),
                            0,
                            0.55,
                            (0, 255, 0),
                        )
                        cv2.putText(
                            frame,
                            ", ".join(labels),
                            (10, h - 10),
                            0,
                            0.6,
                            (0, 255, 255),
                        )
                        frame = np.hstack(
                            [
                                frame,
                                cv2.applyColorMap(
                                    cv2.normalize(
                                        z, None, 0, 255, cv2.NORM_MINMAX
                                    ).astype(np.uint8),
                                    cv2.COLORMAP_MAGMA,
                                ),
                            ]
                        )
                        for key, condition in {
                            "all_limbs": len(points) == 33,
                            "gesture_detected": labels,
                            "brightness_max": b >= 2,
                            "brightness_min": b <= 0.2,
                            "contrast_max": c >= 2,
                            "contrast_min": c <= 0.2,
                        }.items():
                            if condition and key not in captured:
                                Path("snapshots").mkdir(exist_ok=True)
                                if not cv2.imwrite(f"snapshots/pose_{key}.jpg", frame):
                                    raise OSError("Snapshot failed")
                                captured.add(key)
                    else:
                        draw(
                            frame,
                            sample(
                                detect(
                                    pose, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), stamp
                                ),
                                np.zeros((h, w)),
                            ),
                        )
                    cv2.putText(
                        frame,
                        f"FPS {1 / max(1e-9, time.perf_counter() - start):.1f}",
                        (10, 22),
                        0,
                        0.6,
                        (255, 255, 255),
                    )
                    cv2.imshow("Pose", frame)
                    key = cv2.waitKey(1) & 255
                    if key == ord("q"):
                        break
                    if key == ord("l"):
                        low = not low
                    if key == ord("o"):
                        mask = not mask
            finally:
                cv2.destroyAllWindows()
