"""Compare the stored video results with the criteria of docs/PROTOCOL_VIDEOS.md."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def criteria(now: dict, before: dict) -> dict[str, dict]:
    single, stable = now["single_frame"], now["stabilised"]
    old = [before[k]["known_right_share"] for k in ("single_frame", "stabilised")]
    new = [single["known_right_share"], stable["known_right_share"]]
    table = {
        "V1": (new[0] >= 0.75, new[0]),
        "V2": (new[1] >= 0.60, new[1]),
        "V3": (stable["known_never_shown"] <= 5, [stable["known_never_shown"], stable["known_clips"]]),
        "V4": (stable["other_false_share"] <= 0.15, stable["other_false_share"]),
        "V5": (stable["changes_per_minute"] <= 30, stable["changes_per_minute"]),
        "V6": (stable["delay_median_ms"] is not None and stable["delay_median_ms"] <= 400, stable["delay_median_ms"]),
        "V7": (new[0] >= old[0] and new[1] >= old[1], {"now": new, "before": old}),
    }
    return {k: {"met": bool(met), "value": value} for k, (met, value) in table.items()}


def main() -> None:
    now, before = (
        json.loads((RESULTS / f"videos_heldout{n}.json").read_text(encoding="utf-8")) for n in ("", "_before")
    )
    out = criteria(now, before)
    (RESULTS / "videos_criteria.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n", encoding="utf-8")
    for k, v in out.items():
        print(k, "met" if v["met"] else "MISSED", v["value"])


if __name__ == "__main__":
    main()
