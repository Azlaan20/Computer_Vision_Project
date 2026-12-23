import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from perception import __main__ as cli
from perception import capture, inference
from perception.capture import CameraSource, CaptureError, Frame, ImageSource, TimeGuard, VideoSource, scale_to_width
from perception.chain import Chain
from perception.config import Config, Gesture, Temporal
from perception.features import FeatureMatcher
from perception.gestures import NONE, SHAPES, UNKNOWN, Hand, Reading, normalise, recognise
from perception.overlay import draw
from perception.temporal import Stabiliser

S = Gesture()

ROOT = Path(__file__).resolve().parents[1]


def make_hand(shape="open hand", score=0.95, centre=(0.5, 0.6), size=0.2, angle=0.0, aspect=4 / 3) -> Hand:
    """Drawn hand with palm length ``size`` (share of the image height) and the fingers of one of the shapes."""
    p = np.zeros((21, 3))
    want = (1, *SHAPES[shape])
    for f, (x, straight) in enumerate(zip((-0.55, -0.3, 0.0, 0.25, 0.45), want)):
        base = np.array([x, -1.0 if f else -0.4])
        steps = [(0, -0.4), (0, -0.3), (0, -0.25)] if straight else [(0, -0.35), (0.02, 0.3), (0, 0.25)]
        for j in range(4):
            p[1 + 4 * f + j, :2] = base + np.sum(np.reshape(steps[:j], (-1, 2)), axis=0)
    c, s = np.cos(angle), np.sin(angle)
    p[:, :2] = p[:, :2] @ np.array([[c, s], [-s, c]]) * size
    p[:, 0] = p[:, 0] / aspect + centre[0]
    p[:, 1] += centre[1]
    return Hand(p, score, "Left")


class FakeHands:
    def __init__(self, hands):
        self.hands, self.closed, self.times = iter(hands), 0, []

    def detect(self, image, t_ms):
        self.times.append(t_ms)
        return next(self.hands)

    def close(self):
        self.closed += 1


def picture(shift=0, size=(240, 320)):
    big = np.random.default_rng(0).integers(0, 255, (size[0] // 8, size[1] // 8 + 8, 3), dtype=np.uint8)
    big = cv2.resize(big, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    return big[:, shift : shift + size[1]].copy()


# --- capture


def test_missing_camera_and_missing_file(monkeypatch):
    released = []
    fake = SimpleNamespace(isOpened=lambda: False, release=lambda: released.append(1))
    monkeypatch.setattr(capture.cv2, "VideoCapture", lambda _: fake)
    with pytest.raises(CaptureError, match="cannot open camera 3"):
        CameraSource(3)
    assert released == [1]
    with pytest.raises(CaptureError, match="start at 0"):
        CameraSource(-1)
    with pytest.raises(CaptureError, match="no such file"):
        VideoSource("nothing.avi")


def test_camera_skips_lost_frames_and_reports_a_dead_camera(monkeypatch):
    answers = [(True, picture()), (False, None), (True, picture())] + [(False, None)] * 20
    fake = SimpleNamespace(
        isOpened=lambda: True, release=lambda: None, set=lambda *_: None, read=lambda: answers.pop(0)
    )
    monkeypatch.setattr(capture.cv2, "VideoCapture", lambda _: fake)
    source, got = CameraSource(0, max_failures=3), []
    with pytest.raises(CaptureError, match="stopped"):
        for f in source.frames():
            got.append(f.index)
    assert got == [0, 2]


def test_time_stamps_are_checked():
    g, im = TimeGuard(max_gap_ms=500), picture()
    times = [(0, 0), (1, 33), (2, 33), (3, 20), (4, np.nan), (5, -1), (7, 200), (6, 230), (8, 900)]
    assert [g.check(Frame(i, t, im)) for i, t in times] == [True, True, False, False, False, False, True, False, True]
    assert (g.accepted, g.refused, g.pauses) == (4, 5, 1)
    assert g.reasons == {"repeated time": 1, "out of order": 2, "invalid time": 2}


def test_missing_frames_are_counted():
    g, im = TimeGuard(), picture()
    for i in (0, 1, 5, 6):
        g.check(Frame(i, 33.0 * i, im))
    assert g.missing == 3


def test_scaling_keeps_the_aspect_ratio_and_never_enlarges():
    assert scale_to_width(np.zeros((720, 1280, 3), np.uint8), 640).shape == (360, 640, 3)
    small = np.zeros((100, 200, 3), np.uint8)
    assert scale_to_width(small, 640) is small


@pytest.mark.parametrize("bad", [None, np.zeros((20, 20)), np.zeros((20, 20, 3)), np.zeros((2, 20, 3), np.uint8)])
def test_unusable_images_are_refused(bad):
    with pytest.raises(ValueError, match="frame"):
        Chain(FakeHands([])).process(Frame(0, 0.0, bad))


# --- geometry of the hand


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_is_recognised_at_any_place_size_and_angle(shape):
    for kw in ({}, {"centre": (0.3, 0.7)}, {"size": 0.1}, {"angle": 1.0}, {"angle": -2.0, "size": 0.12}):
        r = recognise(make_hand(shape, **kw), S, 4 / 3)
        assert r.label == shape, kw
        assert r.confidence > 0.8


def test_normalisation_removes_position_size_and_aspect_ratio():
    a = normalise(make_hand(size=0.2, aspect=4 / 3).points, 4 / 3)
    b = normalise(make_hand(size=0.1, centre=(0.2, 0.3), aspect=16 / 9).points, 16 / 9)
    assert np.allclose(a, b, atol=1e-9)
    assert np.linalg.norm(a[9]) == pytest.approx(1)
    with pytest.raises(ValueError, match="coincide"):
        normalise(np.zeros((21, 3)), 1.0)


def test_empty_weak_small_and_cut_off_hands_are_not_judged():
    cases = {
        "no hand": None,
        "low hand score": make_hand(score=0.3),
        "hand is too small": make_hand(size=0.01),
        "hand is cut off": make_hand(centre=(0.5, 0.1)),
    }
    for reason, hand in cases.items():
        assert recognise(hand, S, 4 / 3) == Reading(NONE, 0.0, reason)


def test_unclear_shape_is_unknown():
    p = make_hand("fist").points.copy()
    p[17:21] = make_hand("open hand").points[17:21]  # only the little finger is straight
    assert recognise(Hand(p, 0.95), S, 4 / 3).label == UNKNOWN


def test_damaged_landmarks_are_refused():
    with pytest.raises(ValueError, match="21"):
        Hand(np.zeros((20, 3)), 1.0)
    with pytest.raises(ValueError, match="finite"):
        Hand(np.full((21, 3), np.nan), 1.0)


# --- temporal step


def feed(labels, dt=33.0, settings=None):
    st = Stabiliser(settings)
    return [st.update(k * dt, Reading(x, 0.0 if x == NONE else 0.9)) for k, x in enumerate(labels)]


def test_single_wrong_frames_change_nothing():
    labels = ["fist"] * 20
    labels[8], labels[14] = "open hand", UNKNOWN
    out = [s.label for s in feed(labels)]
    assert out[:2] == [NONE, NONE]
    assert set(out[2:]) == {"fist"}


def test_transition_takes_a_bounded_time():
    out = feed(["fist"] * 20 + ["open hand"] * 20)
    change = next(k for k, s in enumerate(out) if s.label == "open hand")
    assert 20 < change <= 20 + 7  # within 60 % of the window
    assert sum(s.changed for s in out) == 2


def test_hidden_hand_is_held_for_a_short_time_only():
    out = feed(["fist"] * 10 + [NONE] * 4 + ["fist"] * 5 + [NONE] * 20)
    assert [s.state for s in out[10:14]] == ["held"] * 4
    assert {s.label for s in out[10:19]} == {"fist"}
    assert out[-1].label == NONE
    assert sum(s.label == "fist" for s in out[19:]) == 7  # 250 ms


def test_long_pause_forgets_everything_and_time_must_increase():
    st = Stabiliser()
    for k in range(10):
        st.update(33.0 * k, Reading("fist", 0.9))
    s = st.update(5000, Reading("fist", 0.9))
    assert (s.label, s.state, s.changed) == (NONE, "reset", True) or (s.label, s.state) == (NONE, "reset")
    with pytest.raises(ValueError, match="increase"):
        st.update(4000, Reading("fist", 0.9))


# --- features


def test_feature_matching_finds_a_known_shift():
    m = FeatureMatcher()
    assert m.update(picture(0)) is None
    r = m.update(picture(16))
    assert r.inliers.sum() > 20
    assert r.shift == pytest.approx((-16, 0), abs=1.0)
    blank = m.update(np.zeros((240, 320, 3), np.uint8))
    assert blank.shift is None
    assert len(blank.pairs) == 0


@pytest.mark.parametrize(("angle", "scale"), [(0, 0.8), (15, 1.0), (30, 1.25), (180, 1.0)])
def test_feature_matching_follows_rotation_and_scale(angle, scale):
    image = cv2.imread(str(ROOT / "evaluation" / "still_source.jpg"))
    h, w = image.shape[:2]
    move = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m = FeatureMatcher()
    m.update(image)
    r = m.update(cv2.warpAffine(image, move, (w, h)))
    before, now = r.pairs[r.inliers][:, :2], r.pairs[r.inliers][:, 2:]
    assert len(now) > 40
    error = np.linalg.norm(before @ move[:, :2].T + move[:, 2] - now, axis=1)
    assert np.median(error) < 2
    assert np.percentile(error, 95) < 5


def test_feature_matching_rejects_a_part_that_moves_differently():
    image = cv2.imread(str(ROOT / "evaluation" / "still_source.jpg"))
    _h, w = image.shape[:2]
    moved = image.copy()
    moved[:, w // 2 :] = np.roll(image, 25, axis=0)[:, w // 2 :]  # the right half slides down, the left half stays
    m = FeatureMatcher()
    m.update(image)
    r = m.update(moved)
    shift = np.linalg.norm(r.pairs[r.inliers][:, 2:] - r.pairs[r.inliers][:, :2], axis=1)
    assert 0 < r.inliers.sum() < len(r.pairs)
    assert max((shift < 5).mean(), (abs(shift - 25) < 5).mean()) > 0.95  # one movement, not a mixture


def test_feature_matching_finds_nothing_common_in_noise():
    rng = np.random.default_rng(1)
    m = FeatureMatcher()
    m.update(rng.integers(0, 255, (240, 320, 3), np.uint8))
    r = m.update(rng.integers(0, 255, (240, 320, 3), np.uint8))
    assert r.inliers.sum() < 10


# --- chain


def test_offline_replay_is_deterministic_and_closes_everything(tmp_path):
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
    for k in range(12):
        w.write(picture(2 * k))
    w.release()
    runs = []
    for _ in range(2):
        hands = FakeHands([None] * 2 + [make_hand("two fingers")] * 10)
        chain = Chain(hands)
        results = list(chain.run(VideoSource(path)))
        runs.append([cli.record(r) for r in results])
        assert hands.closed == 1
        assert hands.times == [50.0 * k for k in range(12)]
    assert runs[0] == runs[1]
    assert runs[0][-1]["stable"] == "two fingers"
    assert runs[0][-1]["matches"][1] > 10


def test_refused_frames_do_not_reach_the_model():
    hands = FakeHands([make_hand()] * 3)
    chain, im = Chain(hands), picture()
    out = [chain.process(Frame(i, t, im)) for i, t in ((0, 0.0), (1, 40.0), (2, 10.0), (3, 80.0))]
    assert out[2] is None
    assert hands.times == [0.0, 40.0, 80.0]


def test_resources_are_released_after_an_error():
    class Broken(FakeHands):
        def detect(self, image, t_ms):
            raise RuntimeError("model failed")

    closed = []
    source = SimpleNamespace(frames=lambda: iter([Frame(0, 0.0, picture())]), close=lambda: closed.append(1))
    hands = Broken([])
    with pytest.raises(RuntimeError, match="model failed"):
        list(Chain(hands).run(source))
    assert hands.closed == 1
    assert closed == [1]


def test_depth_is_reused_between_its_frames_and_drawn():
    calls = []

    def estimate(image):
        calls.append(1)
        return np.linspace(0, 1, image.shape[0])[:, None].repeat(image.shape[1], 1)

    chain = Chain(FakeHands([make_hand()] * 7), SimpleNamespace(estimate=estimate))
    results = [chain.process(Frame(k, 33.0 * k, picture())) for k in range(7)]
    assert len(calls) == 2
    assert 0 < results[-1].hand_nearness < 1
    assert draw(results[-1], label="test").shape == (240, 640, 3)


def test_relative_depth_has_no_unit_and_refuses_bad_maps():
    d = inference.relative(np.array([[2.0, 4.0], [6.0, 3.0]]))
    assert (d.min(), d.max()) == (0, 1)
    assert not inference.relative(np.full((3, 3), 5.0)).any()
    with pytest.raises(ValueError, match="depth"):
        inference.relative(np.array([[np.nan, 1.0]]))


# --- models, settings, command line


def test_missing_and_changed_models_are_refused(tmp_path):
    for name in inference.MODELS:
        with pytest.raises(inference.ModelError, match="missing"):
            inference.model_path(name, tmp_path)
        (tmp_path / name).write_bytes(b"something else")
        with pytest.raises(inference.ModelError, match="pinned"):
            inference.model_path(name, tmp_path)


def test_settings_are_checked(tmp_path):
    f = tmp_path / "c.json"
    f.write_text('{"temporal": {"window_ms": 200}, "view": {"depth": false}}')
    c = Config.load(f)
    assert c.temporal.window_ms == 200
    assert not c.view.depth
    f.write_text('{"temporal": {"windw": 200}}')
    with pytest.raises(ValueError, match="windw"):
        Config.load(f)
    with pytest.raises(ValueError, match="leave"):
        Config(temporal=Temporal(enter=0.3, leave=0.5))


def test_command_line_reports_errors_and_writes_lines(tmp_path, monkeypatch, capsys):
    assert cli.main(["--video", str(tmp_path / "no.avi")]) == 1
    assert "no such file" in capsys.readouterr().out
    for k in range(5):
        cv2.imwrite(str(tmp_path / f"{k}.png"), picture(k))
    (tmp_path / "2.png").write_bytes(b"broken")
    monkeypatch.setattr(cli, "HandTracker", lambda _: FakeHands([make_hand("fist")] * 5))
    out = tmp_path / "run.jsonl"
    assert cli.main(["--images", str(tmp_path), "--no-depth", "--out", str(out)]) == 0
    assert "4 frames, 0 refused, 1 missing" in capsys.readouterr().out
    assert [json.loads(x)["index"] for x in out.read_text().splitlines()] == [0, 1, 3, 4]


@pytest.mark.skipif(not (inference.WEIGHTS / "hand_landmarker.task").is_file(), reason="models not downloaded")
def test_real_models_load_and_find_no_hand_in_noise():
    tracker = inference.HandTracker()
    try:
        assert tracker.detect(picture(), 0.0) is None
    finally:
        tracker.close()
    d = inference.DepthEstimator().estimate(picture())
    assert d.shape == (240, 320)
    assert (d.min(), d.max()) == (0, 1)


@pytest.mark.skipif(not (inference.WEIGHTS / "hand_landmarker.task").is_file(), reason="models not downloaded")
def test_real_depth_is_repeatable_and_mirrors_with_the_image():
    image = cv2.imread(str(ROOT / "evaluation" / "still_source.jpg"))
    model = inference.DepthEstimator()
    d, again, mirrored = model.estimate(image), model.estimate(image), model.estimate(image[:, ::-1].copy())
    assert d.shape == image.shape[:2]
    assert np.isfinite(d).all()
    assert np.array_equal(d, again)
    assert np.corrcoef(d.ravel(), mirrored[:, ::-1].ravel())[0, 1] > 0.9  # relative depth, compared without a unit


def test_image_source_needs_images(tmp_path):
    with pytest.raises(CaptureError, match="no images"):
        ImageSource(tmp_path)


def test_sections_cover_the_image_and_points_are_mapped_back():
    assert inference.views(1.0) == [(0.0, 0.0, 1.0)]
    seen = np.zeros((100, 100), bool)
    for x, y, size in inference.views(0.6)[1:]:
        seen[round(100 * y) : round(100 * (y + size)), round(100 * x) : round(100 * (x + size))] = True
    assert seen.all()

    class Point:
        x, y, z = 0.5, 0.25, 0.1

    class Side:
        score, category_name = 0.9, "Left"

    class Model:
        def __init__(self):
            self.sizes = []

        def detect(self, frame):
            self.sizes.append((frame.width, frame.height))
            found = len(self.sizes) >= 3  # found in the second section: right, top

            class R:
                hand_landmarks = [[Point()] * 21] if found else []
                handedness = [[Side()]] if found else []

            return R()

    tracker = inference.HandTracker()
    tracker.close()
    tracker._model = model = Model()
    image = np.full((100, 200, 3), 128, np.uint8)
    hands = [tracker.detect(image, t) for t in range(4)]
    assert hands[:2] == [None, None]
    assert model.sizes == [(200, 100), (120, 60), (120, 60), (120, 60)]  # stays in the section with the hand
    assert np.allclose(hands[2].points[0], [0.4 + 0.5 * 0.6, 0.25 * 0.6, 0.06])
    for t in range(4, 8):
        tracker.detect(image, t)
    assert model.sizes[-2:] == [(200, 100), (200, 100)]  # after five frames the whole image is tried and kept


def test_ok_sign_is_not_an_open_hand():
    hand = make_hand("open hand")
    assert recognise(hand, Gesture(), 4 / 3).label == "open hand"
    hand.points[4] = hand.points[8] + [0.01, 0, 0]  # tip of the thumb on the tip of the index finger
    r = recognise(hand, Gesture(), 4 / 3)
    assert (r.label, r.reason) == (UNKNOWN, "thumb touches index finger")
    assert recognise(hand, Gesture(pinch=0), 4 / 3).label == "open hand"


def test_only_dark_images_are_brightened():
    bright, dark = np.full((20, 20, 3), 120, np.uint8), np.full((20, 20, 3), 20, np.uint8)
    assert inference.brighten(bright, 70) is bright
    assert abs(inference.brighten(dark, 70).mean() - 110) < 2
    assert inference.brighten(np.zeros((20, 20, 3), np.uint8), 70).max() == 0
