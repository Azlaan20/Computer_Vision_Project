from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import pipeline as p
from benchmark import fixture, run


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.empty((0, 2, 3)),
        np.zeros((2, 2)),
        np.zeros((1, 2, 4)),
        np.ones((2, 2, 3)),
    ],
)
def test_bad(frame):
    with pytest.raises(ValueError):
        p.adjust(frame)


@pytest.mark.parametrize(
    "b,c,expected", [(0, 1, 0), (2, 2, 255), (1, 0, 0), (1, 0.5, 50)]
)
def test_light(b, c, expected):
    f = np.full((9, 9, 3), 100, np.uint8)
    assert (p.adjust(f, b, c) == expected).all()
    assert not p.adjust(f, mask=True)[4, 4].any()
    assert p.adjust(f, low=True)[0, 0, 0] == 30


def test_sample():
    points = [
        SimpleNamespace(x=x, y=x, visibility=v)
        for x, v in [(-0.01, 1), (0, 1), (0.999, 1), (1, 1), (0.3, 0.1), (np.nan, 1)]
    ]
    out = p.sample(points, np.arange(4).reshape(2, 2))
    assert set(out) == {1, 2} and out[2][2] == 3 and out[1][2] == 0
    with pytest.raises(ValueError):
        p.sample([], np.array([[np.inf]]))


@pytest.mark.parametrize(
    "points,expected",
    [
        ({}, []),
        ({11: (80, 5), 13: (120, 5)}, []),
        ({11: (80, 5), 13: (120, 5), 15: (160, 5)}, ["Left Point"]),
        ({12: (160, 5), 14: (120, 5), 16: (80, 5)}, ["Right Point"]),
        ({11: (80, 5), 13: (160, 5), 15: (120, 5)}, []),
        ({11: (80, 5), 13: (110, 5), 15: (150, 5)}, []),
        ({11: (220, 5), 12: (120, 5), 15: (300, 5), 16: (40, 5)}, ["T-Pose"]),
        ({11: (220, 5), 12: (120, 5), 15: (220, 2), 16: (120, 2)}, ["Hands Up"]),
        ({15: (40, 5), 16: (60, 5), 23: (40, 5), 24: (60, 5)}, ["Hands on Hips"]),
    ],
)
def test_pose(points, expected):
    assert p.gestures(points, 480) == expected


@pytest.mark.parametrize("opened", [True, False])
def test_cleanup(monkeypatch, opened):
    closed = []
    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda _: SimpleNamespace(
            isOpened=lambda: opened,
            release=lambda: closed.append(True),
            set=lambda *_: None,
        ),
    )

    def read_frame():
        with p.capture(0):
            raise OSError("read")

    with pytest.raises(OSError, match="read" if opened else "Cannot open"):
        read_frame()
    assert closed == [True]


def test_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "CACHE", tmp_path)
    with pytest.raises(FileNotFoundError):
        p.checked("pose.task")
    (tmp_path / "pose.task").write_bytes(b"bad")
    with pytest.raises(ValueError):
        p.checked("pose.task")


@pytest.mark.parametrize("data", [b"", b"corrupt"])
def test_corrupt(tmp_path, data):
    path = tmp_path / "broken.avi"
    path.write_bytes(data)
    with pytest.raises((OSError, ValueError)):
        run(path)


@pytest.mark.parametrize("fps", [10, 30])
def test_video(tmp_path, fps):
    path = tmp_path / "test.avi"
    fixture(path, fps)
    with p.capture(str(path)) as cap:
        assert cap.get(cv2.CAP_PROP_FPS) == fps
        assert sum(cap.read()[0] for _ in range(31)) == 30


def test_weights():
    model = p.Pipeline()
    try:
        frame = p.adjust(cv2.imread("pose_all_limbs.jpg")[:, :640])
        points, labels, z, features, ms = model.process(frame, 0)
        assert (
            points
            and z.shape == frame.shape[:2]
            and np.ptp(z) > 0
            and features
            and ms > 0
        )
        assert set(labels) <= {
            "Hands Up",
            "Hands on Hips",
            "T-Pose",
            "Left Point",
            "Right Point",
        }
    finally:
        model.pose.close()
