"""Compare the stored results with the criteria of docs/PROTOCOL.md: python evaluation/evaluate.py"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def criteria(photos: dict, clips: dict, timing: dict) -> dict[str, dict]:
    clean = photos["cases"]["clean"]
    f1 = {k: c["macro_f1"] for k, c in photos["cases"].items()}
    precision = [clean["classes"][k]["precision"] for k in ("one finger", "two fingers")]
    recall = [clean["classes"][k]["recall"] for k in ("one finger", "two fingers", "open hand", "fist")]
    plain = {k: c["single_frame"] for k, c in clips["cases"].items()}
    stable = {k: c["stabilised"] for k, c in clips["cases"].items()}
    gain = stable["disturbed"]["right_share"] - plain["disturbed"]["right_share"]
    flicker = [stable[k]["changes_per_minute"] / plain[k]["changes_per_minute"] for k in plain]
    delay = stable["calm"]["delay_median_ms"] - plain["calm"]["delay_median_ms"]
    missed = [stable[k]["missed"] - plain[k]["missed"] for k in plain]
    p95 = timing["complete"]["ms"]["end_to_end"]["p95"]
    table = {
        "G1": (f1["clean"] >= 0.80, f1["clean"]),
        "G2": (min(precision) >= 0.90, precision),
        "G3": (min(recall) >= 0.70, recall),
        "G4": (f1["dark"] >= 0.55, f1["dark"]),
        "G5": (f1["covered"] >= 0.58, f1["covered"]),
        "G6": (gain >= 0.05, gain),
        "G7": (max(flicker) <= 1 / 3, flicker),
        "G8": (delay <= 200, delay),
        "G9": (max(missed) <= 6, missed),
        "G10": (p95 <= 100, p95),
    }
    return {k: {"met": bool(met), "value": value} for k, (met, value) in table.items()}


def main() -> None:
    names = ("photos_heldout", "sequences_heldout", "timing")
    out = criteria(*(json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8")) for n in names))
    text = json.dumps(out, indent=1)
    (RESULTS / "criteria.json").write_text(text + "\n", newline="\n", encoding="utf-8")
    print(text)
    print(f"{sum(c['met'] for c in out.values())} of {len(out)} criteria met")


if __name__ == "__main__":
    main()
