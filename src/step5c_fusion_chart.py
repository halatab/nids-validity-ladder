"""Step 5C: chart detection rate per attack type from the saved test results.

Run from the project folder, after step5b_fusion_test.py. This reads only the
saved CSV files, so it can be rerun freely without touching test rows again.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from step5a_fusion_tune import SETTINGS_PATH
from step5b_fusion_test import HELP_PATH

PLOT_PATH = Path("results/fusion_detection_by_attack.png")

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = [("kitnet", "KitNET alone", "#2a78d6"), ("timing", "Timing alone", "#eb6834"), ("best_fusion", "Best fusion", "#1baf7a")]


def main() -> None:
    best_name = json.loads(SETTINGS_PATH.read_text())["best_fusion"]
    table = pd.read_csv(HELP_PATH).sort_values("rows", ascending=True)
    positions = np.arange(len(table))
    height = 0.26

    fig, ax = plt.subplots(figsize=(10, 9), dpi=160, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for offset, (column, label, color) in zip((height, 0, -height), SERIES):
        legend_label = f"{label} ({best_name})" if column == "best_fusion" else label
        ax.barh(positions + offset, table[column] * 100, height=height - 0.03, color=color, label=legend_label)

    ax.set_yticks(positions, [f"{name}  (n={rows:,})" for name, rows in zip(table["Label"], table["rows"])])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Detection rate on test rows (%), at a 1% false positive target", color=TEXT_SECONDARY)
    ax.set_title(
        "Detection by attack type: KitNET, timing and best fusion",
        color=TEXT_PRIMARY,
        loc="left",
        fontsize=13,
        pad=34,
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.legend(
        frameon=False,
        labelcolor=TEXT_PRIMARY,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncols=3,
        borderaxespad=0.2,
        handlelength=1.2,
    )

    fig.tight_layout()
    fig.savefig(PLOT_PATH, facecolor=SURFACE)
    print(f"saved {PLOT_PATH}")


if __name__ == "__main__":
    main()
