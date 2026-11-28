"""Part D: build the same splits as the 2017 pipeline, on the 2018 clean data.

Run from the project folder, after c18_clean.py. Benign flows go 60/20/20 into
train/val/test; attacks 50/50 into val/test; the attack-val half is split again
50/50 into timing_train and fusion_val. Seed 42, stratified by Label, with row_id.
Runs the same leakage audit. Writes only into results2018/splits/.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from c18_config import CLEAN_PARQUET, FEATURES_2017, SEED, SPLITS2018_DIR

META_COLUMNS = ["Label", "is_attack", "day", "row_id"]


def save(name: str, df: pd.DataFrame, idx: np.ndarray) -> None:
    sub = df.iloc[idx]
    sub[FEATURES_2017].to_parquet(SPLITS2018_DIR / f"{name}.parquet", index=False)
    sub[META_COLUMNS].to_parquet(SPLITS2018_DIR / f"{name}_meta.parquet", index=False)


def main() -> None:
    SPLITS2018_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_PARQUET)
    labels = df["Label"].to_numpy()
    benign = np.flatnonzero(df["is_attack"].to_numpy() == 0)
    attack = np.flatnonzero(df["is_attack"].to_numpy() == 1)

    b_train, b_rest = train_test_split(benign, train_size=0.6, random_state=SEED)
    b_val, b_test = train_test_split(b_rest, test_size=0.5, random_state=SEED)
    a_val, a_test = train_test_split(attack, test_size=0.5, random_state=SEED, stratify=labels[attack])
    t_train, f_val = train_test_split(a_val, test_size=0.5, random_state=SEED, stratify=labels[a_val])

    splits = {
        "benign_train": b_train, "benign_val": b_val, "benign_test": b_test,
        "attack_val": a_val, "attack_test": a_test,
        "timing_train_attack": t_train, "fusion_val_attack": f_val,
    }
    for name, idx in splits.items():
        save(name, df, idx)

    print("=== Split sizes ===")
    for name, idx in splits.items():
        print(f"{name:<20}{len(idx):>10,}")

    # The five base splits must partition the dataset; timing/fusion are a re-split of a_val.
    base = {k: splits[k] for k in ["benign_train", "benign_val", "benign_test", "attack_val", "attack_test"]}
    print("\n=== Part D: leakage audit ===")
    all_ids = [df["row_id"].to_numpy()[idx] for idx in base.values()]
    concat = np.concatenate(all_ids)
    print(f"PASS base splits cover every row once: {len(concat) == len(df) and len(np.unique(concat)) == len(df)}")
    from itertools import combinations
    pairs_ok = all(len(np.intersect1d(a, b)) == 0 for a, b in combinations(all_ids, 2))
    print(f"PASS no row in two base splits: {pairs_ok}")
    tt = df["row_id"].to_numpy()[t_train]; fv = df["row_id"].to_numpy()[f_val]
    av = df["row_id"].to_numpy()[a_val]
    print(f"PASS timing_train + fusion_val partition attack_val: "
          f"{len(np.intersect1d(tt, fv)) == 0 and set(tt) | set(fv) == set(av)}")
    test_ids = np.r_[df['row_id'].to_numpy()[b_test], df['row_id'].to_numpy()[a_test]]
    train_like = np.r_[df['row_id'].to_numpy()[b_train], tt]
    print(f"PASS no test row in any training split: {len(np.intersect1d(test_ids, train_like)) == 0}")

    print("\n=== Attack types per split (val/test) ===")
    print(pd.DataFrame({
        "attack_val": df["Label"].iloc[a_val].value_counts(),
        "attack_test": df["Label"].iloc[a_test].value_counts(),
        "timing_train": df["Label"].iloc[t_train].value_counts(),
        "fusion_val": df["Label"].iloc[f_val].value_counts(),
    }).to_string())


if __name__ == "__main__":
    main()
