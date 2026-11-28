"""Step 2D: sanity-check KitNET's validation scores and plot benign vs attack.

Run from the project folder after step2c_kitnet.py.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SCORES_PATH = Path("results/kitnet_val_scores.parquet")
PLOT_PATH = Path("results/kitnet_score_histogram.png")
MAIN_SCORE = "rmse_200k"

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BENIGN_COLOR = "#2a78d6"
ATTACK_COLOR = "#eb6834"


def summarise(scores: pd.DataFrame, column: str) -> None:
    values = scores[column]
    if not np.isfinite(values).all():
        print(f"WARNING: {column} has {(~np.isfinite(values)).sum()} non-finite scores")
    print(f"\n=== {column} ===")
    print(values.groupby(scores["is_attack"].map({0: "benign", 1: "attack"})).agg(["mean", "median"]).to_string())
    print(f"ROC-AUC: {roc_auc_score(scores['is_attack'], values):.4f}")


def per_attack_table(scores: pd.DataFrame, column: str = MAIN_SCORE) -> pd.DataFrame:
    """AUC of each attack type against all benign rows, and its catch rate at 1% false alarms."""
    benign = scores[scores["is_attack"] == 0][column].to_numpy()
    threshold = np.quantile(benign, 0.99)
    rows = []
    for label, group in scores[scores["is_attack"] == 1].groupby("Label"):
        y_true = np.r_[np.zeros(len(benign)), np.ones(len(group))]
        y_score = np.r_[benign, group[column].to_numpy()]
        rows.append(
            {
                "Label": label,
                "rows": len(group),
                "median": group[column].median(),
                "auc": roc_auc_score(y_true, y_score),
                "caught_at_1pct_fa": (group[column] > threshold).mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("auc", ascending=False)


def plot(scores: pd.DataFrame, column: str = MAIN_SCORE, path: Path = PLOT_PATH, name: str = "KitNET") -> None:
    auc = roc_auc_score(scores["is_attack"], scores[column])
    benign = scores[scores["is_attack"] == 0][column].to_numpy()
    attack = scores[scores["is_attack"] == 1][column].to_numpy()

    positive = scores[column][scores[column] > 0]
    low, high = positive.quantile(0.0005), positive.quantile(0.9995)
    bins = np.geomspace(low, high, 70)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=160, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for values, color, group in ((benign, BENIGN_COLOR, "Benign"), (attack, ATTACK_COLOR, "Attack")):
        ax.hist(values, bins=bins, color=color, alpha=0.35, histtype="stepfilled")
        ax.hist(values, bins=bins, color=color, linewidth=2, histtype="step", label=f"{group} ({len(values):,} flows)")

    ax.set_xscale("log")
    ax.set_xlabel("Reconstruction error (RMSE, log scale)", color=TEXT_SECONDARY)
    ax.set_ylabel("Flows per bin", color=TEXT_SECONDARY)
    ax.set_title(
        f"{name}: benign vs attack scores on validation flows (ROC-AUC {auc:.3f})",
        color=TEXT_PRIMARY,
        loc="left",
        fontsize=13,
        pad=12,
    )
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, length=0, which="both")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, labelcolor=TEXT_PRIMARY)

    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    print(f"\nsaved {path}")


def main() -> None:
    scores = pd.read_parquet(SCORES_PATH)
    print(scores["is_attack"].map({0: "benign", 1: "attack"}).value_counts().to_string())

    for column in ("rmse_55k", MAIN_SCORE):
        summarise(scores, column)

    print("\n=== Per attack type, 200k model ===")
    print(per_attack_table(scores).to_string(index=False))

    plot(scores)


if __name__ == "__main__":
    main()
