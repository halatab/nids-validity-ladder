"""Steps 3B to 3E: train and compare the timing classifiers, then save the better one.

Run from the project folder, after step3a_timing_split.py.

Models train on benign_train rows plus timing_train_attack, and are compared on
benign_val plus fusion_val_attack. Test rows are scored and saved for later, but no
metric is computed on them here.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SPLIT_DIR = Path("splits")
RESULTS_DIR = Path("results")
METRICS_PATH = RESULTS_DIR / "timing_model_metrics.csv"
RECALL_PATH = RESULTS_DIR / "timing_recall_by_attack.csv"
MODEL_PATH = RESULTS_DIR / "timing_model.joblib"
SCORES_PATH = RESULTS_DIR / "timing_scores.parquet"

RANDOM_STATE = 42
N_BENIGN_TRAIN = 200_000
TREE_MAX_DEPTH = 8
DECISION_THRESHOLD = 0.5
LOW_FALSE_ALARM_RATE = 0.01

TIMING_FEATURES = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Flow Packets/s", "Flow Bytes/s",
    "Packet Length Variance", "Packet Length Std", "Average Packet Size",
    "Active Mean", "Active Std",
    "Idle Mean", "Idle Std",
]


def load_split(name: str, columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_parquet(SPLIT_DIR / f"{name}.parquet", columns=columns),
        pd.read_parquet(SPLIT_DIR / f"{name}_meta.parquet"),
    )


def load_pair(benign_name: str, attack_name: str, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    benign_x, benign_meta = load_split(benign_name, features)
    attack_x, attack_meta = load_split(attack_name, features)
    return (
        pd.concat([benign_x, attack_x], ignore_index=True),
        pd.concat([benign_meta, attack_meta], ignore_index=True),
    )


def check_features() -> list[str]:
    available = pd.read_parquet(SPLIT_DIR / "fusion_val_attack.parquet").columns
    missing = [name for name in TIMING_FEATURES if name not in available]
    print(f"Requested {len(TIMING_FEATURES)} features, missing: {missing or 'none'}")
    return [name for name in TIMING_FEATURES if name in available]


def build_training_set(features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    benign_x, _ = load_split("benign_train", features)
    benign_x = benign_x.sample(n=N_BENIGN_TRAIN, random_state=RANDOM_STATE)
    attack_x, _ = load_split("timing_train_attack", features)
    train_x = pd.concat([benign_x, attack_x], ignore_index=True)
    train_y = np.r_[np.zeros(len(benign_x), dtype=int), np.ones(len(attack_x), dtype=int)]
    print(f"Training rows: {len(benign_x):,} benign + {len(attack_x):,} attack = {len(train_x):,}")

    constant = [name for name in features if train_x[name].nunique() == 1]
    print(f"Constant features: {constant or 'none'}")
    print(f"Features with negative values: {[n for n in features if (train_x[n] < 0).any()] or 'none'}")
    return train_x, train_y


def overall_metrics(name: str, y_true: np.ndarray, proba: np.ndarray) -> dict:
    predicted = (proba >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted).ravel()
    benign_proba = proba[y_true == 0]
    low_fa_threshold = np.quantile(benign_proba, 1 - LOW_FALSE_ALARM_RATE)
    return {
        "model": name,
        "precision": precision_score(y_true, predicted),
        "recall": recall_score(y_true, predicted),
        "f1": f1_score(y_true, predicted),
        "roc_auc": roc_auc_score(y_true, proba),
        "false_alarm_rate": fp / (fp + tn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        # Coarse scores can tie, so the achieved false alarm rate is shown as well.
        "low_fa_threshold": low_fa_threshold,
        "low_fa_rate_achieved": (benign_proba > low_fa_threshold).mean(),
        "recall_at_low_fa": (proba[y_true == 1] > low_fa_threshold).mean(),
    }


def recall_by_attack(name: str, meta: pd.DataFrame, proba: np.ndarray, low_fa_threshold: float) -> pd.DataFrame:
    attacks = meta["is_attack"].to_numpy() == 1
    frame = pd.DataFrame({"Label": meta["Label"].to_numpy()[attacks], "proba": proba[attacks]})
    grouped = frame.groupby("Label")["proba"]
    return pd.DataFrame(
        {
            "model": name,
            "rows": grouped.size(),
            "recall": grouped.apply(lambda v: (v >= DECISION_THRESHOLD).mean()),
            "recall_at_low_fa": grouped.apply(lambda v: (v > low_fa_threshold).mean()),
        }
    ).reset_index()


def main() -> None:
    print("=== Part B: training set ===")
    features = check_features()
    train_x, train_y = build_training_set(features)

    print("\n=== Part C: training ===")
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=TREE_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    for name, model in models.items():
        model.fit(train_x, train_y)
        print(f"trained {name}")

    val_x, val_meta = load_pair("benign_val", "fusion_val_attack", features)
    y_val = val_meta["is_attack"].to_numpy()
    print(f"\n=== Part D: evaluation on {len(val_x):,} rows ({y_val.mean():.1%} attack) ===")

    probabilities = {name: model.predict_proba(val_x)[:, 1] for name, model in models.items()}
    metrics = pd.DataFrame([overall_metrics(name, y_val, proba) for name, proba in probabilities.items()])
    per_attack = pd.concat(
        [
            recall_by_attack(name, val_meta, probabilities[name], row.low_fa_threshold)
            for name, row in zip(metrics["model"], metrics.itertuples())
        ],
        ignore_index=True,
    )
    metrics.to_csv(METRICS_PATH, index=False)
    per_attack.to_csv(RECALL_PATH, index=False)

    print(metrics.set_index("model").T.round(4).to_string())
    print("\nRecall per attack type at threshold 0.5:")
    print(
        per_attack.pivot(index="Label", columns="model", values="recall")
        .join(per_attack.drop_duplicates("Label").set_index("Label")["rows"])
        .sort_values("rows", ascending=False)
        .round(3)
        .to_string()
    )
    print("\nRecall per attack type at 1% false alarms:")
    print(per_attack.pivot(index="Label", columns="model", values="recall_at_low_fa").round(3).to_string())

    print("\n=== Part E: selection ===")
    best_name = metrics.loc[metrics["f1"].idxmax(), "model"]
    auc_name = metrics.loc[metrics["roc_auc"].idxmax(), "model"]
    print(f"Best by F1: {best_name}.  Best by ROC-AUC: {auc_name}.")
    best = models[best_name]
    joblib.dump(best, MODEL_PATH)

    if best_name == "decision_tree":
        importance = pd.Series(best.feature_importances_, index=features).sort_values(ascending=False)
        print("\nTop tree features:")
        print(importance.head(8).round(4).to_string())

    # Validation here means unseen rows only. timing_train_attack is left out
    # because scores on rows a model trained on are not trustworthy for fusion.
    test_x, test_meta = load_pair("benign_test", "attack_test", features)
    saved = pd.concat(
        [
            val_meta.assign(split="fusion_val", timing_proba=probabilities[best_name]),
            test_meta.assign(split="test", timing_proba=best.predict_proba(test_x)[:, 1]),
        ],
        ignore_index=True,
    )
    columns = ["row_id", "split", "Label", "is_attack", "timing_proba"]
    saved[columns].to_parquet(SCORES_PATH, index=False)
    print(f"\nSaved {MODEL_PATH} and {SCORES_PATH}")
    print(saved["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
