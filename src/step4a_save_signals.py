"""Step 4A: save Signal 2 (time-only tree) and the flow_statistics variant.

Run from the project folder, after step3b_timing_classifier.py.

Each model gets a joblib file and a parquet file of scores for the fusion
validation rows and test rows, with row IDs. No metric is computed on test rows.
"""

import shutil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from step3b_timing_classifier import (
    MODEL_PATH as OLD_24_FEATURE_MODEL,
    RANDOM_STATE,
    SCORES_PATH as OLD_24_FEATURE_SCORES,
    TIMING_FEATURES,
    TREE_MAX_DEPTH,
    build_training_set,
    load_pair,
)
from step3c_timing_only_check import SIZE_BASED

RESULTS_DIR = Path("results")
TIME_ONLY_MODEL = RESULTS_DIR / "timing_time_only_model.joblib"
TIME_ONLY_SCORES = RESULTS_DIR / "timing_time_only_scores.parquet"
FLOW_STATS_MODEL = RESULTS_DIR / "flow_statistics_model.joblib"
FLOW_STATS_SCORES = RESULTS_DIR / "flow_statistics_scores.parquet"
ID_COLUMNS = ["row_id", "split", "Label", "is_attack"]


def save_time_only() -> None:
    features = [name for name in TIMING_FEATURES if name not in SIZE_BASED]
    train_x, train_y = build_training_set(features)
    tree = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE)
    tree.fit(train_x, train_y)
    joblib.dump(tree, TIME_ONLY_MODEL)

    scored = []
    for split, benign_name, attack_name in (
        ("fusion_val", "benign_val", "fusion_val_attack"),
        ("test", "benign_test", "attack_test"),
    ):
        x, meta = load_pair(benign_name, attack_name, features)
        scored.append(meta.assign(split=split, timing_time_only_score=tree.predict_proba(x)[:, 1]))

    scores = pd.concat(scored, ignore_index=True)[ID_COLUMNS + ["timing_time_only_score"]]
    scores.to_parquet(TIME_ONLY_SCORES, index=False)
    print(f"Saved {TIME_ONLY_MODEL} and {TIME_ONLY_SCORES}: {len(scores):,} rows, {len(features)} features")


def save_flow_statistics() -> None:
    shutil.copy2(OLD_24_FEATURE_MODEL, FLOW_STATS_MODEL)
    scores = pd.read_parquet(OLD_24_FEATURE_SCORES).rename(columns={"timing_proba": "flow_statistics_score"})
    scores.to_parquet(FLOW_STATS_SCORES, index=False)
    print(f"Saved {FLOW_STATS_MODEL} and {FLOW_STATS_SCORES}: {len(scores):,} rows")


def main() -> None:
    save_time_only()
    save_flow_statistics()


if __name__ == "__main__":
    main()
