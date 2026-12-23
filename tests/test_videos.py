import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import evaluate_videos  # noqa: E402
import videos  # noqa: E402


def test_only_the_settled_part_of_the_gesture_counts():
    labels = ["fist"] * 10 + ["none"] * 5 + ["open hand"] * 6 + ["fist"] * 4 + ["none"] * 5
    r = videos.measure(labels, 10, 25, "open hand", 25)
    assert (r["held"], r["right"], r["wrong"], r["changes"]) == (10, 6, 4, 1)
    assert r["delay_ms"] == 200
    r = videos.measure(labels, 10, 25, None, 25)  # another sign: every named gesture is wrong
    assert (r["right"], r["wrong"]) == (0, 10)
    assert videos.measure(["unknown"] * 20, 0, 20, "fist", 25)["delay_ms"] is None


def test_split_keeps_people_apart():
    conf = json.loads((ROOT / "evaluation" / "videos.json").read_text(encoding="utf-8"))
    users = {v["user"] for v in conf["videos"].values()}
    assert len(users) == 19
    assert set(conf["development_users"]) < users
    assert sum(v["user"] not in conf["development_users"] for v in conf["videos"].values()) == 80


def test_criteria_catch_a_worse_program():
    part = {"known_right_share": 0.9, "known_never_shown": 0, "known_clips": 48, "other_false_share": 0.0}
    good = {k: part | {"changes_per_minute": 5, "delay_median_ms": 300} for k in ("single_frame", "stabilised")}
    assert all(v["met"] for v in evaluate_videos.criteria(good, good).values())
    bad = copy.deepcopy(good)
    bad["stabilised"].update(known_right_share=0.5, known_never_shown=6, delay_median_ms=None)
    out = evaluate_videos.criteria(bad, good)
    assert [k for k, v in out.items() if not v["met"]] == ["V2", "V3", "V6", "V7"]
