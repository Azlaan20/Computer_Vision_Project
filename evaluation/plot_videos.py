"""Figure of the held-out videos from the stored results: python evaluation/plot_videos.py (needs matplotlib)"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "13": "one finger",
    "14": "two fingers",
    "11": "open hand, shown briefly",
    "15": "other sign A",
    "25": "other sign B",
}
BLUE, ORANGE = "#2c4bd1", "#d07a00"


def main() -> None:
    runs = [
        json.loads((ROOT / "evaluation" / "results" / f"videos_heldout{n}.json").read_text(encoding="utf-8"))
        for n in ("_before", "")
    ]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=130, sharey=True)
    for ax, how, title in zip(axes, ("single_frame", "stabilised"), ("Single frame", "After the temporal step")):
        for k, (run, color, label) in enumerate(zip(runs, (ORANGE, BLUE), ("before", "now"))):
            values = [100 * run[how]["by_class"][c]["right_share"] for c in NAMES]
            bars = ax.barh([i + 0.37 * k for i in range(len(NAMES))], values, 0.34, color=color, label=label)
            ax.bar_label(bars, [f"{v:.0f}" for v in values], padding=3, color="0.25", fontsize=10)
        ax.set(title=title, xlim=(0, 112), xlabel="right frames [%]")
        ax.set_yticks([i + 0.18 for i in range(len(NAMES))], NAMES.values())
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncols=2)
    fig.savefig(ROOT / "docs" / "videos.png")


if __name__ == "__main__":
    main()
