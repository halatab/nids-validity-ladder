"""Step 3C: how much of the timing tree's skill comes from time-only features?

Run from the project folder, after step3b_timing_classifier.py.

The requested feature list includes four columns that depend on packet size. This
trains the same tree without them and compares it on the same validation rows. It
is a diagnostic only: the saved model and score file are not changed.
"""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from step3b_timing_classifier import (
    RANDOM_STATE,
    TIMING_FEATURES,
    TREE_MAX_DEPTH,
    build_training_set,
    load_pair,
    overall_metrics,
    recall_by_attack,
)

OUTPUT_PATH = Path("results/timing_only_recall_by_attack.csv")
SIZE_BASED = ["Packet Length Variance", "Packet Length Std", "Average Packet Size", "Flow Bytes/s"]


def main() -> None:
    features = [name for name in TIMING_FEATURES if name not in SIZE_BASED]
    print(f"Using {len(features)} time-only features")
    train_x, train_y = build_training_set(features)

    tree = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE)
    tree.fit(train_x, train_y)

    val_x, val_meta = load_pair("benign_val", "fusion_val_attack", features)
    proba = tree.predict_proba(val_x)[:, 1]
    metrics = overall_metrics("time_only_tree", val_meta["is_attack"].to_numpy(), proba)
    per_attack = recall_by_attack("time_only_tree", val_meta, proba, metrics["low_fa_threshold"])
    per_attack.to_csv(OUTPUT_PATH, index=False)

    print(pd.Series(metrics).to_string())
    print("\nPer attack type:")
    print(per_attack.drop(columns="model").sort_values("rows", ascending=False).round(3).to_string(index=False))
    print("\nTop features:")
    print(pd.Series(tree.feature_importances_, index=features).sort_values(ascending=False).head(6).round(4).to_string())


if __name__ == "__main__":
    main()
