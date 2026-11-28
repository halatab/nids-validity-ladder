"""Step 2F: test score-level fusion of the raw and log KitNET models.

Run from the project folder, after steps 2C and 2E. No retraining is needed.

The two RMSE scales differ, so each score is first turned into a percentile of
benign traffic. Half of the benign validation rows set those percentiles and the
alarm thresholds. Everything is then measured on the other half plus the attacks,
so the false alarm rates are not taken from the rows that set the thresholds.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAW_PATH = Path("results/kitnet_val_scores.parquet")
LOG_PATH = Path("results/kitnet_val_scores_log.parquet")
OUTPUT_PATH = Path("results/kitnet_val_scores_fusion.parquet")
RAW, LOG = "rmse_200k", "rmse_log"
FALSE_ALARM_RATES = (0.01, 0.05)
RANDOM_STATE = 42


def benign_percentile(values: np.ndarray, calibration: np.ndarray) -> np.ndarray:
    """Fraction of calibration benign scores that each value exceeds."""
    return np.searchsorted(np.sort(calibration), values, side="right") / len(calibration)


def main() -> None:
    raw = pd.read_parquet(RAW_PATH)
    log = pd.read_parquet(LOG_PATH)
    if not raw["Label"].equals(log["Label"]):
        raise ValueError("Score files are not row-aligned")

    scores = raw[["Label", "is_attack", "day", RAW]].copy()
    scores[LOG] = log[LOG]

    # Shuffled so calibration rows are not tied to any file order.
    benign_rows = np.flatnonzero(scores["is_attack"].to_numpy() == 0)
    np.random.default_rng(RANDOM_STATE).shuffle(benign_rows)
    calibration_rows = benign_rows[: len(benign_rows) // 2]
    is_calibration = np.zeros(len(scores), dtype=bool)
    is_calibration[calibration_rows] = True
    scores["is_calibration"] = is_calibration

    raw_pct = benign_percentile(scores[RAW].to_numpy(), scores[RAW].to_numpy()[is_calibration])
    log_pct = benign_percentile(scores[LOG].to_numpy(), scores[LOG].to_numpy()[is_calibration])
    scores["fusion_mean"] = (raw_pct + log_pct) / 2
    scores["fusion_max"] = np.maximum(raw_pct, log_pct)
    scores.to_parquet(OUTPUT_PATH, index=False)

    held_out = scores[~scores["is_calibration"]]
    benign = held_out[held_out["is_attack"] == 0]
    attack = held_out[held_out["is_attack"] == 1]
    calibration = scores[scores["is_calibration"]]
    print(f"calibration benign: {len(calibration):,}  held-out benign: {len(benign):,}  attacks: {len(attack):,}")

    methods = {"raw": RAW, "log": LOG, "fusion mean": "fusion_mean", "fusion max": "fusion_max"}
    print("\n=== Overall, held-out rows ===")
    for name, column in methods.items():
        parts = [f"{name:<12} AUC {roc_auc_score(held_out['is_attack'], held_out[column]):.4f}"]
        for rate in FALSE_ALARM_RATES:
            threshold = calibration[column].quantile(1 - rate)
            parts.append(
                f"target {rate:.0%}: caught {(attack[column] > threshold).mean():.3f}"
                f" real FA {(benign[column] > threshold).mean():.3f}"
            )
        print("  ".join(parts))

    print("\n=== Caught per attack type at a 1% false alarm target ===")
    table = {"rows": attack["Label"].value_counts()}
    for name, column in methods.items():
        threshold = calibration[column].quantile(0.99)
        table[name] = attack.groupby("Label")[column].apply(lambda v: (v > threshold).mean())
    print(pd.DataFrame(table).sort_values("rows", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
