"""Step 6B (scoring half): score the adversarial sets with the FROZEN signal models.

Run from the project folder, after the evasion step. Nothing is tuned or fitted
here: the KitNET model and the two trees are loaded from disk and only used to
score. The slow part is KitNET (one Python call per row), so this is a separate
script and its output is reused by step7b.

Outputs results/evasion/adversarial_scores.parquet with, per row:
    row_id, Label, condition (idealized|repaired), and the three raw signal scores
    kitnet_score, timing_time_only_score, flow_statistics_score.
"""

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from step6_config import EVASION_DIR

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

KITNET_MODEL = Path("results/kitnet_model.joblib")
TIME_ONLY_MODEL = Path("results/timing_time_only_model.joblib")
FLOW_STATS_MODEL = Path("results/flow_statistics_model.joblib")
OUTPUT_PATH = EVASION_DIR / "adversarial_scores.parquet"

CONDITIONS = {
    "idealized": EVASION_DIR / "adversarial_idealized.parquet",
    "repaired": EVASION_DIR / "adversarial_repaired.parquet",
}


def kitnet_rmse(net, matrix: np.ndarray) -> np.ndarray:
    rmse = np.empty(len(matrix))
    start = time.perf_counter()
    for i, row in enumerate(matrix):
        rmse[i] = net.execute(row)
        if (i + 1) % 50_000 == 0:
            print(f"  kitnet scored {i + 1:,} rows, {time.perf_counter() - start:.0f}s", flush=True)
    return rmse


def main() -> None:
    columns = joblib.load(EVASION_DIR / "generator_meta.joblib")["columns"]
    net = joblib.load(KITNET_MODEL)
    time_tree = joblib.load(TIME_ONLY_MODEL)
    flow_tree = joblib.load(FLOW_STATS_MODEL)

    frames = []
    for condition, path in CONDITIONS.items():
        df = pd.read_parquet(path)
        feats = df[columns]
        print(f"Scoring {condition}: {len(df):,} rows", flush=True)
        scores = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "Label": df["Label"].to_numpy()})
        scores["condition"] = condition
        scores["kitnet_score"] = kitnet_rmse(net, feats.to_numpy("float64"))
        scores["timing_time_only_score"] = time_tree.predict_proba(feats[list(time_tree.feature_names_in_)])[:, 1]
        scores["flow_statistics_score"] = flow_tree.predict_proba(feats[list(flow_tree.feature_names_in_)])[:, 1]
        frames.append(scores)

    pd.concat(frames, ignore_index=True).to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
