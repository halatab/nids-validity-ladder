"""Step 3A: divide the attack validation rows between timing training and fusion.

Run from the project folder, after step2a_split.py has saved row_id.

Half of attack_val trains the timing classifier. The other half stays unseen so it
can be used to evaluate the classifier and, later, to fit the fusion model. The test
splits are not read.

Also writes results/kitnet_val_scores_with_ids.parquet, which adds row_id to the
KitNET scores and marks which attack rows are usable for fusion. Only attacks marked
fusion_val are unseen by the timing classifier.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from step2c_kitnet import load_validation

SPLIT_DIR = Path("splits")
KITNET_SCORES_PATH = Path("results/kitnet_val_scores_fusion.parquet")
KITNET_IDS_PATH = Path("results/kitnet_val_scores_with_ids.parquet")
RANDOM_STATE = 42


def save_subset(name: str, features: pd.DataFrame, meta: pd.DataFrame, rows: np.ndarray) -> None:
    features.iloc[rows].to_parquet(SPLIT_DIR / f"{name}.parquet", index=False)
    meta.iloc[rows].to_parquet(SPLIT_DIR / f"{name}_meta.parquet", index=False)


def label_kitnet_rows(fusion_ids: np.ndarray) -> None:
    """Give the saved KitNET scores their row IDs, then mark each row's role."""
    _, validation_meta = load_validation()
    scores = pd.read_parquet(KITNET_SCORES_PATH)
    if not validation_meta["Label"].equals(scores["Label"]):
        raise ValueError("KitNET scores do not line up with the validation rows")

    scores.insert(0, "row_id", validation_meta["row_id"].to_numpy())
    is_attack = scores["is_attack"].to_numpy() == 1
    scores["timing_role"] = np.select(
        [~is_attack, np.isin(scores["row_id"], fusion_ids)],
        ["benign_val", "fusion_val"],
        default="timing_train",
    )
    scores.to_parquet(KITNET_IDS_PATH, index=False)
    print("\n=== KitNET-scored rows by role ===")
    print(scores["timing_role"].value_counts().to_string())


def main() -> None:
    features = pd.read_parquet(SPLIT_DIR / "attack_val.parquet")
    meta = pd.read_parquet(SPLIT_DIR / "attack_val_meta.parquet")

    # Stratified, as in step 2, so rare attack types land on both sides.
    timing_rows, fusion_rows = train_test_split(
        np.arange(len(meta)),
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=meta["Label"],
    )
    save_subset("timing_train_attack", features, meta, timing_rows)
    save_subset("fusion_val_attack", features, meta, fusion_rows)

    print("=== Attack validation split ===")
    print(f"timing_train_attack {len(timing_rows):>9,} rows")
    print(f"fusion_val_attack   {len(fusion_rows):>9,} rows")
    print(
        pd.DataFrame(
            {
                "timing_train_attack": meta["Label"].iloc[timing_rows].value_counts(),
                "fusion_val_attack": meta["Label"].iloc[fusion_rows].value_counts(),
            }
        ).to_string()
    )

    label_kitnet_rows(meta["row_id"].to_numpy()[fusion_rows])


if __name__ == "__main__":
    main()
