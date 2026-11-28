"""Step 5B: evaluate the frozen detectors on the test rows.

Run from the project folder, after step5a_fusion_tune.py. Nothing is fitted here.
The script stops if the frozen file does not match the checksum saved when tuning
ended. The bootstrap resamples test rows with the seed stored in the frozen file.
Its intervals cover test-row sampling only, not uncertainty in the thresholds.
"""

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from step5a_fusion_tune import (
    FROZEN_PATH,
    HASH_PATH,
    MERGED_PATH,
    VAL_METRICS_PATH,
    detector_score,
)

TEST_SPLITS = ["benign_test", "attack_test"]
METRICS_PATH = Path("results/fusion_test_metrics.csv")
PER_ATTACK_PATH = Path("results/fusion_test_recall_by_attack.csv")
BOOTSTRAP_PATH = Path("results/fusion_test_bootstrap.csv")
HELP_PATH = Path("results/fusion_test_help_by_attack.csv")

N_BOOTSTRAP = 1_000
MIN_ROWS_FOR_VERDICT = 30
REALISTIC_ATTACK_SHARE = 0.01


def load_frozen() -> dict:
    digest = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
    if digest != HASH_PATH.read_text().strip():
        raise SystemExit("Frozen file changed after tuning. Refusing to evaluate.")
    print(f"Frozen file verified, sha256 {digest[:16]}...")
    return joblib.load(FROZEN_PATH)


def bootstrap_ci(differences: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    n = len(differences)
    means = [differences[rng.integers(n, size=n)].mean() for _ in range(N_BOOTSTRAP)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def overall_row(name: str, flags: np.ndarray, score: np.ndarray, y: np.ndarray, val_detection: float) -> dict:
    tp = int(flags[y == 1].sum())
    fp = int(flags[y == 0].sum())
    fn = int((y == 1).sum()) - tp
    tn = int((y == 0).sum()) - fp
    detection = tp / (tp + fn)
    fpr = fp / (fp + tn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    share = REALISTIC_ATTACK_SHARE
    return {
        "detector": name,
        "val_detection_rate": val_detection,
        "detection_rate": detection,
        "false_positive_rate": fpr,
        "precision": precision,
        "f1": 2 * precision * detection / (precision + detection) if precision + detection else 0.0,
        "roc_auc": roc_auc_score(y, score),
        "precision_if_1pct_attacks": detection * share / (detection * share + fpr * (1 - share)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def compare(name: str, baseline: str, flags: dict, y: np.ndarray, rng: np.random.Generator) -> dict:
    attack_diff = flags[name][y == 1].astype(float) - flags[baseline][y == 1].astype(float)
    benign_diff = flags[name][y == 0].astype(float) - flags[baseline][y == 0].astype(float)
    low, high = bootstrap_ci(attack_diff, rng)
    fpr_low, fpr_high = bootstrap_ci(benign_diff, rng)
    return {
        "detector": name,
        "baseline": baseline,
        "detection_difference": attack_diff.mean(),
        "ci_low": low,
        "ci_high": high,
        "ci_excludes_zero": low > 0 or high < 0,
        "fpr_difference": benign_diff.mean(),
        "fpr_ci_low": fpr_low,
        "fpr_ci_high": fpr_high,
    }


def attack_verdict(rows: int, versus_kitnet: tuple, versus_timing: tuple) -> str:
    if rows < MIN_ROWS_FOR_VERDICT:
        return "too few rows to judge"
    better_than_kitnet, better_than_timing = versus_kitnet[0] > 0, versus_timing[0] > 0
    if better_than_kitnet and better_than_timing:
        return "helps: beats both signals"
    if better_than_kitnet:
        return "beats KitNET only"
    if better_than_timing:
        return "beats timing only"
    return "no help"


def main() -> None:
    frozen = load_frozen()
    test = pd.read_parquet(MERGED_PATH, filters=[("split", "in", TEST_SPLITS)])
    y = test["is_attack"].to_numpy()
    labels = test["Label"].to_numpy()
    print(f"Test rows: {len(test):,} ({(y == 0).sum():,} benign, {(y == 1).sum():,} attack)")

    val_detection = pd.read_csv(VAL_METRICS_PATH).set_index("detector")["detection_rate"]
    rows, flags = [], {}
    for detector in frozen["detectors"]:
        name = detector["name"]
        score = detector_score(detector, test, frozen["kitnet_reference"])
        flags[name] = score > detector["threshold"]
        rows.append(overall_row(name, flags[name], score, y, val_detection[name]))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_PATH, index=False)
    print("\n=== Overall test results ===")
    print(metrics.drop(columns=["tp", "fp", "fn", "tn"]).set_index("detector").T.round(4).to_string())

    attacks = y == 1
    per_attack = pd.DataFrame({name: pd.Series(flag[attacks]).groupby(labels[attacks]).mean() for name, flag in flags.items()})
    per_attack.insert(0, "rows", pd.Series(labels[attacks]).value_counts())
    per_attack = per_attack.sort_values("rows", ascending=False)
    per_attack.to_csv(PER_ATTACK_PATH, index_label="Label")

    rng = np.random.default_rng(frozen["seed"])
    timing_fusions = ["fusion_weighted", "fusion_logistic", "fusion_max"]
    flowstat_fusions = ["flowstat_fusion_weighted", "flowstat_fusion_logistic", "flowstat_fusion_max"]
    pairs = [(name, "kitnet_alone") for name in timing_fusions + flowstat_fusions]
    pairs += [(name, "timing_alone") for name in timing_fusions]
    pairs += [(name, "flow_statistics_alone") for name in flowstat_fusions]
    pairs += [("timing_alone", "kitnet_alone")]
    bootstrap = pd.DataFrame([compare(name, baseline, flags, y, rng) for name, baseline in pairs])
    bootstrap.to_csv(BOOTSTRAP_PATH, index=False)
    print("\n=== Bootstrap 95% intervals on detection and false positive differences ===")
    print(bootstrap.round(4).to_string(index=False))

    best = frozen["best_fusion"]
    help_rows = []
    for label, count in per_attack["rows"].items():
        rows_mask = labels == label
        best_flags = flags[best][rows_mask].astype(float)
        kitnet_flags = flags["kitnet_alone"][rows_mask].astype(float)
        timing_flags = flags["timing_alone"][rows_mask].astype(float)
        versus_kitnet = bootstrap_ci(best_flags - kitnet_flags, rng)
        versus_timing = bootstrap_ci(best_flags - timing_flags, rng)
        help_rows.append(
            {
                "Label": label,
                "rows": count,
                "kitnet": kitnet_flags.mean(),
                "timing": timing_flags.mean(),
                "best_fusion": best_flags.mean(),
                "vs_kitnet_low": versus_kitnet[0],
                "vs_kitnet_high": versus_kitnet[1],
                "vs_timing_low": versus_timing[0],
                "vs_timing_high": versus_timing[1],
                "verdict": attack_verdict(count, versus_kitnet, versus_timing),
            }
        )
    help_table = pd.DataFrame(help_rows)
    help_table.to_csv(HELP_PATH, index=False)
    print(f"\n=== Where {best} helps ===")
    print(help_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
