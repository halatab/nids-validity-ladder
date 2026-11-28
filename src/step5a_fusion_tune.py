"""Step 5A: tune every detector on validation rows, then freeze it to disk.

Run from the project folder, after step4c_merge_and_check.py.

Test rows are never loaded here: the merged table is filtered while it is read.
step5b_fusion_test.py refuses to run if the frozen file has changed since this script.

Selection rule, fixed before any result was seen: the best fusion method is the
one with the highest cross-validated detection rate at 1% false positives, among
the three methods built on the time-only signal.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

MERGED_PATH = Path("results/merged_scores.parquet")
FROZEN_PATH = Path("results/fusion_frozen.joblib")
HASH_PATH = Path("results/fusion_frozen.sha256")
SETTINGS_PATH = Path("results/fusion_settings.json")
GRID_PATH = Path("results/fusion_weight_grid.csv")
CV_PATH = Path("results/fusion_cv_folds.csv")
VAL_METRICS_PATH = Path("results/fusion_validation_metrics.csv")

SEED = 42
TARGET_FPR = 0.01
N_FOLDS = 5
WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
VALIDATION_SPLITS = ["benign_val", "fusion_val_attack"]
METHODS = ["weighted", "logistic", "max"]
SIGNALS = {"timing": "timing_time_only_score", "flow_statistics": "flow_statistics_score"}


def benign_percentile(values: np.ndarray, sorted_reference: np.ndarray) -> np.ndarray:
    """Fraction of benign reference scores at or below each value, in [0, 1]."""
    return np.searchsorted(sorted_reference, values, side="right") / len(sorted_reference)


def threshold_for(benign_scores: np.ndarray) -> float:
    """Cutoff where 'score > cutoff' flags at most TARGET_FPR of benign rows."""
    return float(np.quantile(benign_scores, 1 - TARGET_FPR, method="higher"))


def fit_weighted(kitnet: np.ndarray, timing: np.ndarray, y: np.ndarray) -> tuple[dict, list[dict]]:
    grid = []
    for w in WEIGHT_GRID:
        score = w * kitnet + (1 - w) * timing
        cutoff = threshold_for(score[y == 0])
        grid.append({"w": float(w), "detection": (score[y == 1] > cutoff).mean()})
    best = max(grid, key=lambda row: row["detection"])
    return {"w": best["w"]}, grid


def fit_logistic(kitnet: np.ndarray, timing: np.ndarray, y: np.ndarray) -> dict:
    model = LogisticRegression(class_weight="balanced", random_state=SEED)
    model.fit(np.c_[kitnet, timing], y)
    return {"model": model}


def fit_max(timing: np.ndarray, y: np.ndarray) -> dict:
    return {"timing_reference": np.sort(timing[y == 0])}


def fit_method(method: str, kitnet: np.ndarray, timing: np.ndarray, y: np.ndarray) -> dict:
    if method == "weighted":
        return fit_weighted(kitnet, timing, y)[0]
    if method == "logistic":
        return fit_logistic(kitnet, timing, y)
    return fit_max(timing, y)


def fusion_score(method: str, params: dict, kitnet: np.ndarray, timing: np.ndarray) -> np.ndarray:
    if method == "weighted":
        return params["w"] * kitnet + (1 - params["w"]) * timing
    if method == "logistic":
        return params["model"].predict_proba(np.c_[kitnet, timing])[:, 1]
    return np.maximum(kitnet, benign_percentile(timing, params["timing_reference"]))


def detector_score(detector: dict, frame: pd.DataFrame, kitnet_reference: np.ndarray) -> np.ndarray:
    kitnet = benign_percentile(frame["kitnet_score"].to_numpy(), kitnet_reference)
    if detector["kind"] == "kitnet":
        return kitnet
    timing = frame[detector["signal_column"]].to_numpy()
    if detector["kind"] == "single":
        return timing
    return fusion_score(detector["method"], detector["params"], kitnet, timing)


def cross_validate(signal: str, kitnet: np.ndarray, timing: np.ndarray, y: np.ndarray) -> list[dict]:
    """Tune on four folds, then measure on the fifth, for each method."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for fold, (fit_rows, held_out) in enumerate(folds.split(kitnet, y), start=1):
        for method in METHODS:
            params = fit_method(method, kitnet[fit_rows], timing[fit_rows], y[fit_rows])
            fit_score = fusion_score(method, params, kitnet[fit_rows], timing[fit_rows])
            cutoff = threshold_for(fit_score[y[fit_rows] == 0])
            score = fusion_score(method, params, kitnet[held_out], timing[held_out])
            held_y = y[held_out]
            rows.append(
                {
                    "signal": signal,
                    "method": method,
                    "fold": fold,
                    "w": params.get("w"),
                    "detection_rate": (score[held_y == 1] > cutoff).mean(),
                    "false_positive_rate": (score[held_y == 0] > cutoff).mean(),
                    "roc_auc": roc_auc_score(held_y, score),
                }
            )
    return rows


def build_detector(name: str, kind: str, signal_column: str | None, method: str | None, params: dict | None) -> dict:
    return {"name": name, "kind": kind, "signal_column": signal_column, "method": method, "params": params}


def main() -> None:
    validation = pd.read_parquet(MERGED_PATH, filters=[("split", "in", VALIDATION_SPLITS)])
    if set(validation["split"]) != set(VALIDATION_SPLITS):
        raise ValueError("Unexpected splits loaded")
    y = validation["is_attack"].to_numpy()
    print(f"Loaded validation rows only: {len(validation):,} ({(y == 0).sum():,} benign, {(y == 1).sum():,} attack)")

    print("\n=== Part A: normalise KitNET ===")
    kitnet_reference = np.sort(validation.loc[y == 0, "kitnet_score"].to_numpy())
    kitnet = benign_percentile(validation["kitnet_score"].to_numpy(), kitnet_reference)
    print(f"benign median percentile {np.median(kitnet[y == 0]):.3f}, attack median {np.median(kitnet[y == 1]):.3f}")
    print(f"attacks above every benign validation score: {(kitnet[y == 1] == 1).mean():.1%}")

    print("\n=== Part B: fit fusion methods ===")
    detectors = [
        build_detector("kitnet_alone", "kitnet", None, None, None),
        build_detector("timing_alone", "single", SIGNALS["timing"], None, None),
        build_detector("flow_statistics_alone", "single", SIGNALS["flow_statistics"], None, None),
    ]
    grids, cv_rows = [], []
    for signal, column in SIGNALS.items():
        timing = validation[column].to_numpy()
        weighted, grid = fit_weighted(kitnet, timing, y)
        grids.extend({"signal": signal, **row} for row in grid)
        print(f"{signal}: best w = {weighted['w']}")

        cv_rows.extend(cross_validate(signal, kitnet, timing, y))

        prefix = "fusion" if signal == "timing" else "flowstat_fusion"
        for method in METHODS:
            params = weighted if method == "weighted" else fit_method(method, kitnet, timing, y)
            detectors.append(build_detector(f"{prefix}_{method}", "fusion", column, method, params))

    pd.DataFrame(grids).to_csv(GRID_PATH, index=False)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(CV_PATH, index=False)
    print("\nCross-validated, 5 folds, mean and spread across folds:")
    print(
        cv.groupby(["signal", "method"], sort=False)[["detection_rate", "false_positive_rate", "roc_auc"]]
        .agg(["mean", "std"])
        .round(4)
        .to_string()
    )
    print("\nWeights chosen per fold:")
    print(cv[cv["method"] == "weighted"].pivot(index="signal", columns="fold", values="w").to_string())

    print("\n=== Part C: set thresholds on benign validation ===")
    rows = []
    for detector in detectors:
        score = detector_score(detector, validation, kitnet_reference)
        detector["threshold"] = threshold_for(score[y == 0])
        rows.append(
            {
                "detector": detector["name"],
                "threshold": detector["threshold"],
                "detection_rate": (score[y == 1] > detector["threshold"]).mean(),
                "false_positive_rate": (score[y == 0] > detector["threshold"]).mean(),
                "roc_auc": roc_auc_score(y, score),
            }
        )
    val_metrics = pd.DataFrame(rows)
    val_metrics.to_csv(VAL_METRICS_PATH, index=False)
    print(val_metrics.round(4).to_string(index=False))

    timing_cv = cv[cv["signal"] == "timing"].groupby("method")["detection_rate"].mean()
    best_method = timing_cv.idxmax()
    best_name = f"fusion_{best_method}"
    print(f"\nBest fusion by the fixed rule: {best_name}")

    frozen = {
        "seed": SEED,
        "target_fpr": TARGET_FPR,
        "best_fusion": best_name,
        "kitnet_reference": kitnet_reference,
        "detectors": detectors,
    }
    joblib.dump(frozen, FROZEN_PATH)
    digest = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
    HASH_PATH.write_text(digest)

    settings = {
        "seed_used_everywhere": SEED,
        "target_false_positive_rate": TARGET_FPR,
        "folds": N_FOLDS,
        "weight_grid": WEIGHT_GRID.tolist(),
        "best_fusion": best_name,
        "selection_rule": "highest cross-validated detection rate at 1% FPR, time-only fusions",
        "frozen_file_sha256": digest,
        "detectors": [
            {
                "name": d["name"],
                "threshold": d["threshold"],
                "weight_kitnet": (d["params"] or {}).get("w"),
                "logistic_coefficients": (
                    d["params"]["model"].coef_[0].tolist() if d["method"] == "logistic" else None
                ),
                "logistic_intercept": (
                    d["params"]["model"].intercept_[0].item() if d["method"] == "logistic" else None
                ),
            }
            for d in detectors
        ],
    }
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2))
    print(f"Frozen to {FROZEN_PATH}, sha256 {digest[:16]}...")


if __name__ == "__main__":
    main()
