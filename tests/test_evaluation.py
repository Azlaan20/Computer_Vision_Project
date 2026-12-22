"""The counting rules of the evaluation, without photos and models."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

import build_demo
import photos
import sequences


def test_every_person_is_in_one_split_and_the_share_is_right():
    people = [f"person {k}" for k in range(4000)]
    part = [photos.is_development(p, 0.34) for p in people]
    assert part == [photos.is_development(p, 0.34) for p in people]
    assert 0.31 < np.mean(part) < 0.37


def test_confusion_and_rates_by_hand():
    rows = [("one finger", "one finger"), ("one finger", "none"), ("fist", "one finger"), ("other", "unknown")]
    m = photos.confusion([{"truth": t, "label": x} for t, x in rows])
    r = photos.rates(m)
    assert m.sum() == 4
    assert r["accuracy"] == 0.5
    assert r["classes"]["one finger"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "photos": 2}
    assert r["classes"]["other"]["precision"] == 0.5  # a missed hand counts as "other"
    assert r["classes"]["open hand"]["f1"] is None


def test_summary_counts_people_and_missing_hands():
    rows = [
        {"truth": "fist", "label": "none", "user": "a", "elsewhere": False},
        {"truth": "fist", "label": "fist", "user": "a", "elsewhere": True},
        {"truth": "other", "label": "none", "user": "b", "elsewhere": False},
    ]
    s = photos.summary(rows)
    assert (s["people"], s["no_hand"], s["other_hand"]) == (2, 0.5, pytest.approx(1 / 3))


def test_disturbances():
    rng, image = np.random.default_rng(0), np.full((40, 40, 3), 200, np.uint8)
    assert photos.disturb(image, {}, rng, (0, 0, 9, 9)) is image
    assert photos.disturb(image, {"light": 0.25, "noise": 2}, rng, (0, 0, 9, 9)).mean() == pytest.approx(50, abs=1)
    covered = photos.disturb(image, {"cover": 0.5}, rng, (10, 10, 30, 30))
    assert (covered[20:30, 10:30] == 128).all()
    assert (covered[:20] == 200).all()


def test_clip_has_the_planned_parts_and_is_deterministic():
    pictures = [np.full((50, 40, 3), v, np.uint8) for v in (50, 100, 150)]
    a = list(sequences.clip(pictures, True, np.random.default_rng(3)))
    b = list(sequences.clip(pictures, True, np.random.default_rng(3)))
    assert [w for _, w in a] == [None] * 30 + [0] * 45 + [1] * 45 + [None] * 30
    assert all(np.array_equal(x, y) for (x, _), (y, _) in zip(a, b))
    assert a[0][0].shape == (512, 384, 3)


def test_measure_counts_errors_changes_and_delay():
    truth = [None] * 30 + ["fist"] * 45 + ["open hand"] * 45 + [None] * 30
    perfect = sequences.measure(["none"] * 30 + truth[30:120] + ["unknown"] * 30, truth)
    assert (perfect["right"], perfect["false"], perfect["changes"], perfect["missed"]) == (70, 0, 0, 0)
    assert perfect["delay_ms"] == [0, 0]
    late = [None] * 30 + [None] * 6 + ["fist"] * 39 + ["fist"] * 45 + ["fist"] * 30
    m = sequences.measure([x or "none" for x in late], truth)
    assert (m["right"], m["false"], m["missed"], m["delay_ms"]) == (35, 20, 1, [200.0])


def test_demo_page_agrees_with_the_program():
    assert build_demo.check() == 0
