"""Step 4B: define the fixed evaluation sample and score it with KitNET.

Run from the project folder, which must contain the KitNET package.

The sample holds a random 100,000 rows of each benign split plus every attack row,
so rare attack types are kept whole. KitNET trains once on the same 200,000 benign
rows as step 2C and is saved. If the saved model exists it is reused, never retrained.
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from KitNET.KitNET import KitNET
from step2c_kitnet import AD_GRACE, FM_GRACE, MAX_AUTOENCODER_SIZE, N_TRAIN, SPLIT_DIR

SAMPLE_PATH = Path("results/eval_sample_row_ids.parquet")
MODEL_PATH = Path("results/kitnet_model.joblib")
SCORES_PATH = Path("results/kitnet_scores.parquet")
OLD_SCORES_PATH = Path("results/kitnet_val_scores_with_ids.parquet")

RANDOM_STATE = 42
N_BENIGN_SAMPLE = 100_000
PROGRESS_EVERY = 50_000
# None keeps every row in that split.
SAMPLE_SIZES = {
    "benign_val": N_BENIGN_SAMPLE,
    "fusion_val_attack": None,
    "benign_test": N_BENIGN_SAMPLE,
    "attack_test": None,
}


def load_sample() -> tuple[np.ndarray, pd.DataFrame]:
    """Return sample features and metadata, in a fixed order."""
    all_features, all_meta = [], []
    for name, size in SAMPLE_SIZES.items():
        meta = pd.read_parquet(SPLIT_DIR / f"{name}_meta.parquet")
        positions = np.arange(len(meta))
        if size is not None:
            positions = np.sort(meta.sample(n=size, random_state=RANDOM_STATE).index.to_numpy())
        features = pd.read_parquet(SPLIT_DIR / f"{name}.parquet").iloc[positions]
        all_features.append(features.to_numpy("float64"))
        all_meta.append(meta.iloc[positions].assign(split=name))
    sample = pd.concat(all_meta, ignore_index=True)[["row_id", "split", "Label", "is_attack"]]
    return np.vstack(all_features), sample


def load_or_train() -> KitNET:
    if MODEL_PATH.exists():
        print(f"Reusing saved model {MODEL_PATH}", flush=True)
        return joblib.load(MODEL_PATH)

    train_x = pd.read_parquet(SPLIT_DIR / "benign_train.parquet").iloc[:N_TRAIN].to_numpy("float64")
    net = KitNET(
        n=train_x.shape[1],
        max_autoencoder_size=MAX_AUTOENCODER_SIZE,
        FM_grace_period=FM_GRACE,
        AD_grace_period=AD_GRACE,
    )
    start = time.perf_counter()
    for row in train_x:
        net.train(row)
    print(f"Trained on {len(train_x):,} rows in {time.perf_counter() - start:.0f}s", flush=True)
    joblib.dump(net, MODEL_PATH)
    print(f"Saved {MODEL_PATH}", flush=True)
    return net


def main() -> None:
    sample_x, sample = load_sample()
    sample.to_parquet(SAMPLE_PATH, index=False)
    print(f"Sample: {len(sample):,} rows saved to {SAMPLE_PATH}", flush=True)
    print(sample["split"].value_counts().to_string(), flush=True)

    net = load_or_train()

    start = time.perf_counter()
    rmse = np.empty(len(sample_x))
    for i, row in enumerate(sample_x):
        rmse[i] = net.execute(row)
        if (i + 1) % PROGRESS_EVERY == 0:
            print(f"scored {i + 1:,} rows, {time.perf_counter() - start:.0f}s", flush=True)

    scores = sample.assign(kitnet_score=rmse)
    scores.to_parquet(SCORES_PATH, index=False)
    print(f"Saved {SCORES_PATH}", flush=True)

    # Same rows and settings as step 2C, so scores on shared rows must match it.
    old = pd.read_parquet(OLD_SCORES_PATH)[["row_id", "rmse_200k"]]
    shared = scores.merge(old, on="row_id")
    matches = np.allclose(shared["kitnet_score"], shared["rmse_200k"], rtol=1e-9, atol=0)
    print(f"Reproduces step 2C on {len(shared):,} shared rows: {matches}", flush=True)


if __name__ == "__main__":
    main()
