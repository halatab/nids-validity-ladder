"""Step 6: evaluate the FROZEN detectors against the evasion attacks.

Run from the project folder, after step7a_score_adversarial.py.

Nothing is tuned. Every threshold, weight and model is read from the frozen fusion
files. The frozen checksum is verified first and the script refuses to run on a
mismatch. No test result changes any setting.
"""

import hashlib
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from step5a_fusion_tune import FROZEN_PATH, HASH_PATH, MERGED_PATH, detector_score
from step6_checks import any_violation
from step6_config import EVASION_DIR, FUNCTIONAL_FEATURES, SPLIT_DIR

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

SCORES_PATH = EVASION_DIR / "adversarial_scores.parquet"
TEST_METRICS_PATH = Path("results/fusion_test_metrics.csv")
DETECTION_TABLE_PATH = EVASION_DIR / "step6_detection_rates.csv"
PER_ATTACK_PATH = EVASION_DIR / "step6_detection_by_attack.csv"
BOOTSTRAP_PATH = EVASION_DIR / "step6_bootstrap.csv"
CHART_PATH = EVASION_DIR / "step6_detection_by_detector.png"

SEED = 42
N_BOOT = 1000
CONDITIONS = ["original", "idealized", "repaired"]
PER_ATTACK_DETECTORS = ["kitnet_alone", "timing_alone", "fusion_max", "flow_statistics_alone"]
PALETTE = {"original": "#2a78d6", "idealized": "#eb6834", "repaired": "#1baf7a"}


def verify_checksum() -> None:
    digest = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
    if digest != HASH_PATH.read_text().strip():
        raise SystemExit("REFUSING TO RUN: fusion_frozen.joblib checksum does not match.")
    print(f"Frozen checksum verified: {digest[:16]}...")


def hash_files(paths: list[Path]) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def boot_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    n = len(diff)
    means = np.array([diff[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main() -> None:
    verify_checksum()
    frozen = joblib.load(FROZEN_PATH)
    detectors = {d["name"]: d for d in frozen["detectors"]}
    kitnet_reference = frozen["kitnet_reference"]
    best_fusion = frozen["best_fusion"]
    print(f"Best fusion (frozen): {best_fusion}; seed {SEED}")

    inputs = [SCORES_PATH, EVASION_DIR / "adversarial_idealized.parquet",
              EVASION_DIR / "adversarial_repaired.parquet", MERGED_PATH]
    hashes_before = hash_files(inputs)

    # --- Part A: load and pair ---
    original = pd.read_parquet(MERGED_PATH, filters=[("split", "==", "attack_test")])
    original = original.sort_values("row_id").reset_index(drop=True)
    adv = pd.read_parquet(SCORES_PATH)
    frames = {"original": original}
    for cond in ("idealized", "repaired"):
        frames[cond] = adv[adv["condition"] == cond].sort_values("row_id").reset_index(drop=True)

    base_ids = original["row_id"].to_numpy()
    for cond in ("idealized", "repaired"):
        if not np.array_equal(frames[cond]["row_id"].to_numpy(), base_ids):
            raise ValueError(f"{cond} row_ids do not match original attack_test rows")
    print(f"Part A: {len(base_ids):,} attack rows paired across original/idealized/repaired.")
    print("Version (b) adversarial_filtered.parquet is EMPTY (0 rows) and is not scored.")

    # --- Part B/C: detection per detector per condition at frozen thresholds ---
    flags: dict[str, dict[str, np.ndarray]] = {}
    detection: dict[str, dict[str, float]] = {}
    for name, det in detectors.items():
        flags[name], detection[name] = {}, {}
        for cond in CONDITIONS:
            score = detector_score(det, frames[cond], kitnet_reference)
            flagged = score > det["threshold"]
            flags[name][cond] = flagged
            detection[name][cond] = float(flagged.mean())

    fpr = pd.read_csv(TEST_METRICS_PATH).set_index("detector")["false_positive_rate"]
    table = pd.DataFrame(detection).T[CONDITIONS]
    table["drop_original_minus_repaired"] = table["original"] - table["repaired"]
    table["benign_fpr"] = fpr
    table.to_csv(DETECTION_TABLE_PATH, index_label="detector")
    print("\n=== Part C: detection rate by detector and condition ===")
    print(table.round(4).to_string())

    # --- Part D: per attack type ---
    labels = original["Label"].to_numpy()
    per_attack_rows = []
    for name in PER_ATTACK_DETECTORS:
        for cond in CONDITIONS:
            s = pd.Series(flags[name][cond]).groupby(labels).mean()
            for label, rate in s.items():
                per_attack_rows.append({"detector": name, "Label": label, "condition": cond, "detection": rate})
    per_attack = pd.DataFrame(per_attack_rows)
    per_attack["rows"] = per_attack["Label"].map(pd.Series(labels).value_counts())
    per_attack.to_csv(PER_ATTACK_PATH, index=False)
    print("\n=== Part D: detection by attack type (repaired condition) ===")
    rep = per_attack[per_attack["condition"] == "repaired"].pivot(index="Label", columns="detector", values="detection")
    rep["rows"] = pd.Series(labels).value_counts()
    print(rep.sort_values("rows", ascending=False)[["rows"] + PER_ATTACK_DETECTORS].round(3).to_string())

    # --- Part E: paired bootstrap ---
    rng = np.random.default_rng(SEED)
    boot_rows = []
    # Per-row flags as float, so paired differences are well-defined.
    ff = {name: {cond: flags[name][cond].astype(float) for cond in CONDITIONS} for name in flags}

    def add(name: str, diff: np.ndarray) -> None:
        point, lo, hi = boot_ci(diff, rng)
        boot_rows.append({"comparison": name, "point": point, "ci_low": lo, "ci_high": hi,
                          "ci_excludes_zero": lo > 0 or hi < 0})

    for fus in ("fusion_max", "fusion_weighted", "fusion_logistic"):
        for cond in ("idealized", "repaired"):
            add(f"{fus} - kitnet_alone [{cond}]", ff[fus][cond] - ff["kitnet_alone"][cond])
            add(f"{fus} - timing_alone [{cond}]", ff[fus][cond] - ff["timing_alone"][cond])
    for name in ("kitnet_alone", "timing_alone", "fusion_max", "fusion_weighted", "fusion_logistic"):
        add(f"drop original-repaired [{name}]", ff[name]["original"] - ff[name]["repaired"])
    bootstrap = pd.DataFrame(boot_rows)
    bootstrap.to_csv(BOOTSTRAP_PATH, index=False)
    print("\n=== Part E: paired bootstrap 95% CIs (1,000 resamples, seed 42) ===")
    print(bootstrap.round(4).to_string(index=False))

    # --- Part F: sanity checks ---
    print("\n=== Part F: sanity checks ===")
    columns = joblib.load(EVASION_DIR / "generator_meta.joblib")["columns"]
    orig_meta = pd.read_parquet(SPLIT_DIR / "attack_test_meta.parquet")
    orig_feat = pd.read_parquet(SPLIT_DIR / "attack_test.parquet", columns=columns)
    orig_feat["row_id"] = orig_meta["row_id"].to_numpy()
    orig_feat = orig_feat.sort_values("row_id").reset_index(drop=True)
    for cond, fname in (("idealized", "adversarial_idealized.parquet"), ("repaired", "adversarial_repaired.parquet")):
        adv_feat = pd.read_parquet(EVASION_DIR / fname).sort_values("row_id").reset_index(drop=True)
        same = np.allclose(orig_feat[FUNCTIONAL_FEATURES].to_numpy(), adv_feat[FUNCTIONAL_FEATURES].to_numpy())
        print(f"{cond}: 34 functional features identical to originals: {same}")
        if cond == "repaired":
            passes = ~any_violation(adv_feat[columns])
            print(f"repaired: rows passing the checker: {passes.mean() * 100:.2f}% ({passes.sum():,}/{len(passes):,})")
    hashes_after = hash_files(inputs)
    print(f"no input file changed by this step: {hashes_before == hashes_after}")

    # --- Part G: chart ---
    order = table.drop(columns=["drop_original_minus_repaired", "benign_fpr"]).sort_values("original", ascending=True)
    y = np.arange(len(order))
    h = 0.26
    fig, ax = plt.subplots(figsize=(10, 7), dpi=160, facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for offset, cond in zip((h, 0, -h), CONDITIONS):
        ax.barh(y + offset, order[cond] * 100, height=h - 0.03, color=PALETTE[cond], label=cond)
    ax.set_yticks(y, order.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Detection rate (%) at the frozen 1% false-positive thresholds", color="#52514e")
    ax.set_title("Evasion vs frozen detectors: detection by detector and condition", color="#0b0b0b", loc="left", pad=30)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#e4e3df")
    ax.legend(frameon=False, labelcolor="#0b0b0b", loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3)
    fig.tight_layout()
    fig.savefig(CHART_PATH, facecolor="#fcfcfb")
    print(f"\nSaved {DETECTION_TABLE_PATH}, {PER_ATTACK_PATH}, {BOOTSTRAP_PATH}, {CHART_PATH}")


if __name__ == "__main__":
    main()
