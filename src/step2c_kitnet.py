"""Step 2C: train KitNET on flow features and score validation flows.

Run from the project folder, which must contain the KitNET package.

KitNET's process() stops learning after FM_GRACE + AD_GRACE rows, so it would
learn from only about 55,000 of the 200,000 rows. This script calls train()
directly so that every row is learned from. It also scores the validation rows
at the point where process() would have stopped, so both results can be compared.
Scoring does not change the model, so that checkpoint does not affect training.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from KitNET.KitNET import KitNET

SPLIT_DIR = Path("splits")
OUTPUT_PATH = Path("results/kitnet_val_scores.parquet")

RANDOM_STATE = 42
N_TRAIN = 200_000
N_BENIGN_VAL = 50_000
N_ATTACK_VAL = 50_000
FM_GRACE = 5_000
AD_GRACE = 50_000
MAX_AUTOENCODER_SIZE = 10
PROGRESS_EVERY = 25_000
# process() learns while n_trained <= FM_GRACE + AD_GRACE, which is this many rows.
CHECKPOINT_ROWS = FM_GRACE + AD_GRACE + 1


def load_validation() -> tuple[np.ndarray, pd.DataFrame]:
    """Return validation features and metadata, benign rows first."""
    benign_x = pd.read_parquet(SPLIT_DIR / "benign_val.parquet")
    benign_meta = pd.read_parquet(SPLIT_DIR / "benign_val_meta.parquet")
    attack_x = pd.read_parquet(SPLIT_DIR / "attack_val.parquet")
    attack_meta = pd.read_parquet(SPLIT_DIR / "attack_val_meta.parquet")

    # The split files are already shuffled, so the first rows are a random sample.
    benign_x, benign_meta = benign_x.iloc[:N_BENIGN_VAL], benign_meta.iloc[:N_BENIGN_VAL]

    # Stratified so the sample keeps each attack type's share, rare ones included.
    keep, _ = train_test_split(
        np.arange(len(attack_x)),
        train_size=N_ATTACK_VAL,
        random_state=RANDOM_STATE,
        stratify=attack_meta["Label"],
    )
    attack_x, attack_meta = attack_x.iloc[keep], attack_meta.iloc[keep]

    features = pd.concat([benign_x, attack_x], ignore_index=True).to_numpy("float64")
    meta = pd.concat([benign_meta, attack_meta], ignore_index=True)
    return features, meta


def score(net: KitNET, rows: np.ndarray) -> np.ndarray:
    return np.array([net.execute(row) for row in rows])


def main() -> None:
    train_x = pd.read_parquet(SPLIT_DIR / "benign_train.parquet").iloc[:N_TRAIN].to_numpy("float64")
    val_x, scores = load_validation()
    print(f"train rows: {len(train_x):,}  validation rows: {len(val_x):,}", flush=True)

    net = KitNET(
        n=train_x.shape[1],
        max_autoencoder_size=MAX_AUTOENCODER_SIZE,
        FM_grace_period=FM_GRACE,
        AD_grace_period=AD_GRACE,
    )

    start = time.perf_counter()
    for i, row in enumerate(train_x, start=1):
        net.train(row)
        if i % PROGRESS_EVERY == 0:
            print(f"trained {i:,} rows, {time.perf_counter() - start:.0f}s", flush=True)
        if i == CHECKPOINT_ROWS:
            scores["rmse_55k"] = score(net, val_x)
            print(f"scored validation at {i:,} rows, {time.perf_counter() - start:.0f}s", flush=True)

    scores["rmse_200k"] = score(net, val_x)
    print(f"finished in {time.perf_counter() - start:.0f}s", flush=True)
    print("autoencoders:", len(net.v), " sizes:", sorted(len(group) for group in net.v))

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    scores.to_parquet(OUTPUT_PATH, index=False)
    print(f"saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
