"""Step 2E: test whether a log transform helps KitNET.

Run from the project folder, after step2c_kitnet.py.

Same training rows, validation rows and KitNET settings as step 2C. The only
change is a signed log on every feature, which pulls in extreme values so that
KitNET's min-max scaling no longer squashes typical values towards zero. The
signed form keeps the -1 "not observed" style values valid.

Only validation data is used, so the test splits stay untouched.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from KitNET.KitNET import KitNET
from step2c_kitnet import (
    AD_GRACE,
    FM_GRACE,
    MAX_AUTOENCODER_SIZE,
    N_TRAIN,
    OUTPUT_PATH as BASELINE_PATH,
    SPLIT_DIR,
    load_validation,
    score,
)
from step2d_evaluate import per_attack_table, plot

SCORES_PATH = Path("results/kitnet_val_scores_log.parquet")
PLOT_PATH = Path("results/kitnet_log_score_histogram.png")
COLUMN = "rmse_log"


def signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def main() -> None:
    train_x = pd.read_parquet(SPLIT_DIR / "benign_train.parquet").iloc[:N_TRAIN].to_numpy("float64")
    val_x, scores = load_validation()

    baseline = pd.read_parquet(BASELINE_PATH)
    if not baseline["Label"].equals(scores["Label"]):
        raise ValueError("Validation rows differ from the baseline run")

    net = KitNET(
        n=train_x.shape[1],
        max_autoencoder_size=MAX_AUTOENCODER_SIZE,
        FM_grace_period=FM_GRACE,
        AD_grace_period=AD_GRACE,
    )
    for row in signed_log(train_x):
        net.train(row)
    print("autoencoders:", len(net.v), flush=True)

    scores[COLUMN] = score(net, signed_log(val_x))
    scores.to_parquet(SCORES_PATH, index=False)

    non_finite = (~np.isfinite(scores[COLUMN])).sum()
    print(f"non-finite scores: {non_finite}")

    print("\n=== Overall, baseline vs log ===")
    for name, column, frame in (("baseline", "rmse_200k", baseline), ("log", COLUMN, scores)):
        benign = frame[frame["is_attack"] == 0][column]
        attack = frame[frame["is_attack"] == 1][column]
        print(
            f"{name:<9} AUC {roc_auc_score(frame['is_attack'], frame[column]):.4f}"
            f"  benign median {benign.median():.5f}  attack median {attack.median():.5f}"
            f"  caught at 1% false alarms {(attack > benign.quantile(0.99)).mean():.3f}"
            f"  at 5% {(attack > benign.quantile(0.95)).mean():.3f}"
        )

    print("\n=== Per attack type ===")
    compare = per_attack_table(baseline, "rmse_200k").set_index("Label")[["rows", "auc", "caught_at_1pct_fa"]]
    log_table = per_attack_table(scores, COLUMN).set_index("Label")[["auc", "caught_at_1pct_fa"]]
    compare = compare.join(log_table.add_suffix("_log")).sort_values("auc_log", ascending=False)
    print(compare.round(3).to_string())

    plot(scores, COLUMN, PLOT_PATH, "KitNET with log features")


if __name__ == "__main__":
    main()
