"""Steps 4C to 4E: merge the three signals, audit the splits, and check correlations.

Run from the project folder, after step4a_save_signals.py and step4b_kitnet_rescore.py.

Correlations use validation rows only, because they may guide fusion decisions and
test rows must not influence any decision.
"""

from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from step2c_kitnet import N_TRAIN
from step3b_timing_classifier import N_BENIGN_TRAIN, RANDOM_STATE

SPLIT_DIR = Path("splits")
RESULTS_DIR = Path("results")
SAMPLE_PATH = RESULTS_DIR / "eval_sample_row_ids.parquet"
KITNET_PATH = RESULTS_DIR / "kitnet_scores.parquet"
TIME_ONLY_PATH = RESULTS_DIR / "timing_time_only_scores.parquet"
FLOW_STATS_PATH = RESULTS_DIR / "flow_statistics_scores.parquet"
TIME_ONLY_MODEL = RESULTS_DIR / "timing_time_only_model.joblib"
MERGED_PATH = RESULTS_DIR / "merged_scores.parquet"

TOTAL_ROWS = 2_520_798
SPLITS = ["benign_train", "benign_val", "benign_test", "timing_train_attack", "fusion_val_attack", "attack_test"]
VALIDATION_SPLITS = ["benign_val", "fusion_val_attack"]
TIMING_SCORES = ["timing_time_only_score", "flow_statistics_score"]
FINAL_COLUMNS = ["row_id", "split", "Label", "is_attack", "kitnet_score", *TIMING_SCORES]


def check(name: str, passed: bool) -> None:
    print(f"{'PASS' if passed else 'FAIL'}  {name}")


def part_c() -> pd.DataFrame:
    print("=== Part C: merged table ===")
    merged = (
        pd.read_parquet(KITNET_PATH)
        .merge(pd.read_parquet(TIME_ONLY_PATH)[["row_id", "timing_time_only_score"]], on="row_id", validate="one_to_one")
        .merge(pd.read_parquet(FLOW_STATS_PATH)[["row_id", "flow_statistics_score"]], on="row_id", validate="one_to_one")
    )[FINAL_COLUMNS]
    if len(merged) != len(pd.read_parquet(SAMPLE_PATH)):
        raise ValueError("Merged table lost rows from the sample")
    merged.to_parquet(MERGED_PATH, index=False)

    print(f"Size: {merged.shape[0]:,} rows x {merged.shape[1]} columns")
    print(f"Missing scores: {int(merged.isna().sum().sum())}\n")
    print(merged["split"].value_counts().to_string())
    print()
    print(pd.crosstab(merged["Label"], merged["split"], margins=True, margins_name="total").to_string())
    return merged


def part_d(merged: pd.DataFrame) -> None:
    print("\n=== Part D: leakage audit ===")
    ids = {name: pd.read_parquet(SPLIT_DIR / f"{name}_meta.parquet")["row_id"].to_numpy() for name in SPLITS}

    check("no row is repeated inside any split", all(len(v) == len(np.unique(v)) for v in ids.values()))
    overlaps = {f"{a} & {b}": len(np.intersect1d(ids[a], ids[b])) for a, b in combinations(SPLITS, 2)}
    check("no row appears in two splits (15 pairs)", not any(overlaps.values()))
    check("splits cover every cleaned row exactly once", sum(map(len, ids.values())) == TOTAL_ROWS)
    check(
        "sample rows sit in their stated split",
        all(np.isin(group["row_id"], ids[name]).all() for name, group in merged.groupby("split")),
    )
    check("row_id is unique in the merged table", merged["row_id"].is_unique)

    # Rebuild the exact rows each model was fitted on.
    benign_train = pd.read_parquet(SPLIT_DIR / "benign_train_meta.parquet")
    kitnet_rows = ids["benign_train"][:N_TRAIN]
    timing_rows = np.r_[
        benign_train.sample(n=N_BENIGN_TRAIN, random_state=RANDOM_STATE)["row_id"].to_numpy(),
        ids["timing_train_attack"],
    ]
    test_ids = np.r_[ids["benign_test"], ids["attack_test"]]
    validation_ids = np.r_[ids["benign_val"], ids["fusion_val_attack"]]
    check("no test row was used to train KitNET", not np.isin(test_ids, kitnet_rows).any())
    check("no test row was used to train the tree models", not np.isin(test_ids, timing_rows).any())
    check("no validation row was used to train KitNET", not np.isin(validation_ids, kitnet_rows).any())
    check("no validation row was used to train the tree models", not np.isin(validation_ids, timing_rows).any())

    # Different rows can still hold identical values. This is not a split error, but
    # a test row with a twin in training is easier than a truly new one.
    features = list(joblib.load(TIME_ONLY_MODEL).feature_names_in_)
    train_x = pd.concat(
        [
            pd.read_parquet(SPLIT_DIR / "benign_train.parquet", columns=features)
            .sample(n=N_BENIGN_TRAIN, random_state=RANDOM_STATE),
            pd.read_parquet(SPLIT_DIR / "timing_train_attack.parquet", columns=features),
        ],
        ignore_index=True,
    )
    train_hash = pd.util.hash_pandas_object(train_x, index=False).to_numpy()
    print("\nRows whose time-only values exactly match a tree training row:")
    for name in ("benign_test", "attack_test"):
        test_x = pd.read_parquet(SPLIT_DIR / f"{name}.parquet", columns=features)
        twin = np.isin(pd.util.hash_pandas_object(test_x, index=False).to_numpy(), train_hash)
        print(f"  {name}: {twin.mean():.1%} of {len(twin):,}")


def correlation_rows(frame: pd.DataFrame, group: str) -> list[dict]:
    rows = []
    for column in TIMING_SCORES:
        rows.append(
            {
                "rows": group,
                "signal": column,
                "n": len(frame),
                "pearson": frame["kitnet_score"].corr(frame[column], method="pearson"),
                "spearman": frame["kitnet_score"].corr(frame[column], method="spearman"),
            }
        )
    return rows


def part_e(merged: pd.DataFrame) -> None:
    print("\n=== Part E: KitNET vs timing scores, validation rows only ===")
    validation = merged[merged["split"].isin(VALIDATION_SPLITS)]
    rows = correlation_rows(validation, "all")
    rows += correlation_rows(validation[validation["is_attack"] == 0], "benign")
    rows += correlation_rows(validation[validation["is_attack"] == 1], "attack")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main() -> None:
    merged = part_c()
    part_d(merged)
    part_e(merged)


if __name__ == "__main__":
    main()
