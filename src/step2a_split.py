"""Step 2A: split the cleaned flows into five sets for anomaly detection.

Run from the project folder. Benign flows go 60/20/20 into train, validation and
test. Attack flows go 50/50 into validation and test, so the model never sees an
attack during training.

Each split is saved as two files whose rows line up one to one:
    splits/<name>.parquet         the 77 feature columns only
    splits/<name>_meta.parquet    Label, is_attack, day and row_id, for evaluation only

row_id is the row's position in cicids2017_clean.parquet, so any row can be traced
back and lined up across splits and score files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("cicids2017_clean.parquet")
OUTPUT_DIR = Path("splits")
RANDOM_STATE = 42
META_COLUMNS = ["Label", "is_attack", "day"]
EXPECTED_FEATURES = 77


def main() -> None:
    df = pd.read_parquet(INPUT_PATH)
    feature_columns = df.columns.drop(META_COLUMNS)
    if len(feature_columns) != EXPECTED_FEATURES:
        raise ValueError(f"Expected {EXPECTED_FEATURES} features, found {len(feature_columns)}")

    benign_idx = np.flatnonzero(df["is_attack"].to_numpy() == 0)
    attack_idx = np.flatnonzero(df["is_attack"].to_numpy() == 1)

    benign_train, benign_rest = train_test_split(
        benign_idx, train_size=0.6, random_state=RANDOM_STATE
    )
    benign_val, benign_test = train_test_split(
        benign_rest, test_size=0.5, random_state=RANDOM_STATE
    )
    # Stratified so rare attacks such as Heartbleed (11 flows) land on both sides.
    attack_val, attack_test = train_test_split(
        attack_idx,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=df["Label"].to_numpy()[attack_idx],
    )

    splits = {
        "benign_train": benign_train,
        "benign_val": benign_val,
        "benign_test": benign_test,
        "attack_val": attack_val,
        "attack_test": attack_test,
    }
    if sum(len(idx) for idx in splits.values()) != len(df):
        raise ValueError("Splits do not add up to the full dataset")

    OUTPUT_DIR.mkdir(exist_ok=True)
    print("=== Split sizes ===")
    for name, idx in splits.items():
        subset = df.iloc[idx]
        subset[feature_columns].to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)
        subset[META_COLUMNS].assign(row_id=idx).to_parquet(OUTPUT_DIR / f"{name}_meta.parquet", index=False)
        print(f"{name:<14}{len(idx):>10,} rows  x {len(feature_columns)} features")
    print(f"{'total':<14}{len(df):>10,} rows")

    print("\n=== Attack flows per type ===")
    print(
        pd.DataFrame(
            {
                "attack_val": df["Label"].iloc[attack_val].value_counts(),
                "attack_test": df["Label"].iloc[attack_test].value_counts(),
            }
        ).to_string()
    )


if __name__ == "__main__":
    main()
