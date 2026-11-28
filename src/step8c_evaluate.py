"""Step 7D-G: evaluate frozen detectors against the adaptive (KitNET-aware) attacks.

Run from the project folder, after step8b_level2_search.py. Nothing is retuned; the
frozen checksum is verified first and the script refuses to run on a mismatch.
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

from step5a_fusion_tune import detector_score
from step6_checks import any_violation, report
from step6_config import FUNCTIONAL_FEATURES, SPLIT_DIR
from step8_adaptive_config import (
    ADAPTIVE_DIR, FROZEN_HASH_PATH, FROZEN_PATH, KITNET_MODEL, MERGED_PATH,
    SEED, TIME_ONLY_MODEL, FLOW_STATS_MODEL,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

SAMPLE_PATH = ADAPTIVE_DIR / "level2_sample_row_ids.parquet"
STEP6_REPAIRED = Path("results/evasion/adversarial_repaired.parquet")
TEST_METRICS = Path("results/fusion_test_metrics.csv")
DETECTION_PATH = ADAPTIVE_DIR / "step7_detection_rates.csv"
PER_ATTACK_PATH = ADAPTIVE_DIR / "step7_detection_by_attack.csv"
BOOTSTRAP_PATH = ADAPTIVE_DIR / "step7_bootstrap.csv"
VALIDITY_PATH = ADAPTIVE_DIR / "step7_validity.csv"
CHART_PATH = ADAPTIVE_DIR / "step7_detection_by_detector.png"

N_BOOT = 1000
CONDITIONS = ["original", "step6_repaired", "level1", "level2_vs_kitnet", "level2_vs_fusionmax"]
MADE_HERE = ["level1", "level2_vs_kitnet", "level2_vs_fusionmax"]
PER_ATTACK_DETECTORS = ["kitnet_alone", "timing_alone", "fusion_max"]
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]


def verify_checksum() -> None:
    digest = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
    if digest != FROZEN_HASH_PATH.read_text().strip():
        raise SystemExit("REFUSING TO RUN: fusion_frozen.joblib checksum mismatch.")
    print(f"Frozen checksum verified: {digest[:16]}...")


def kitnet_rmse(net, raw: np.ndarray) -> np.ndarray:
    out = np.empty(len(raw))
    for i, row in enumerate(raw):
        out[i] = net.execute(row)
    return out


def boot_ci(diff: np.ndarray, rng) -> tuple[float, float, float]:
    n = len(diff)
    means = np.array([diff[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main() -> None:
    verify_checksum()
    columns = joblib.load(ADAPTIVE_DIR / "level1_meta.joblib")["columns"]
    frozen = joblib.load(FROZEN_PATH)
    detectors = {d["name"]: d for d in frozen["detectors"]}
    kitnet_reference = frozen["kitnet_reference"]

    sample = pd.read_parquet(SAMPLE_PATH).sort_values("row_id").reset_index(drop=True)
    ids = sample["row_id"].to_numpy()
    labels = sample["Label"].to_numpy()
    print(f"Sample: {len(ids):,} rows")

    # --- assemble feature frames for every condition, aligned by row_id ---
    orig_meta = pd.read_parquet(SPLIT_DIR / "attack_test_meta.parquet")
    orig_feat = pd.read_parquet(SPLIT_DIR / "attack_test.parquet", columns=columns)
    orig_feat["row_id"] = orig_meta["row_id"].to_numpy()
    orig_feat = orig_feat[orig_feat["row_id"].isin(set(ids))].sort_values("row_id").reset_index(drop=True)

    def subset(path: Path) -> pd.DataFrame:
        df = pd.read_parquet(path)
        return df[df["row_id"].isin(set(ids))].sort_values("row_id").reset_index(drop=True)

    feats = {
        "original": orig_feat,
        "step6_repaired": subset(STEP6_REPAIRED),
        "level1": subset(ADAPTIVE_DIR / "level1_adversarial.parquet"),
        "level2_vs_kitnet": subset(ADAPTIVE_DIR / "level2_vs_kitnet.parquet"),
        "level2_vs_fusionmax": subset(ADAPTIVE_DIR / "level2_vs_fusionmax.parquet"),
    }
    for cond, df in feats.items():
        if not np.array_equal(df["row_id"].to_numpy(), ids):
            raise ValueError(f"{cond} row_ids not aligned to the sample")

    # --- Part D: validity of the sets made here ---
    print("\n=== Part D: validity ===")
    net = joblib.load(KITNET_MODEL)
    time_tree = joblib.load(TIME_ONLY_MODEL)
    flow_tree = joblib.load(FLOW_STATS_MODEL)
    validity_rows = []
    for cond in MADE_HERE:
        df = feats[cond]
        passes = ~any_violation(df[columns])
        func_same = np.allclose(df[FUNCTIONAL_FEATURES].to_numpy(), orig_feat[FUNCTIONAL_FEATURES].to_numpy())
        validity_rows.append({"condition": cond, "pass_rate": round(passes.mean(), 5),
                              "n_valid": int(passes.sum()), "functional_identical": bool(func_same)})
        print(f"{cond}: checker pass {passes.mean() * 100:.2f}%, functional identical {func_same}")
    pd.DataFrame(validity_rows).to_csv(VALIDITY_PATH, index=False)

    # --- score every condition with the three raw signals ---
    scored = {}
    for cond, df in feats.items():
        print(f"scoring {cond} ...", flush=True)
        f = df[columns]
        scored[cond] = pd.DataFrame({
            "kitnet_score": kitnet_rmse(net, f.to_numpy("float64")),
            "timing_time_only_score": time_tree.predict_proba(f[list(time_tree.feature_names_in_)])[:, 1],
            "flow_statistics_score": flow_tree.predict_proba(f[list(flow_tree.feature_names_in_)])[:, 1],
        })

    # --- Part E: detection at frozen thresholds ---
    flags = {name: {} for name in detectors}
    detection = {name: {} for name in detectors}
    for name, det in detectors.items():
        for cond in CONDITIONS:
            score = detector_score(det, scored[cond], kitnet_reference)
            flags[name][cond] = score > det["threshold"]
            detection[name][cond] = float(flags[name][cond].mean())

    fpr = pd.read_csv(TEST_METRICS).set_index("detector")["false_positive_rate"]
    table = pd.DataFrame(detection).T[CONDITIONS]
    table["benign_fpr"] = fpr
    table.to_csv(DETECTION_PATH, index_label="detector")
    print("\n=== Part E: detection rate by detector and condition ===")
    print(table.round(4).to_string())

    # per attack type
    rows = []
    for name in PER_ATTACK_DETECTORS:
        for cond in CONDITIONS:
            s = pd.Series(flags[name][cond]).groupby(labels).mean()
            for label, rate in s.items():
                rows.append({"detector": name, "condition": cond, "Label": label, "detection": rate})
    per_attack = pd.DataFrame(rows)
    per_attack["rows"] = per_attack["Label"].map(pd.Series(labels).value_counts())
    per_attack.to_csv(PER_ATTACK_PATH, index=False)

    # --- Part F: paired bootstrap ---
    rng = np.random.default_rng(SEED)
    ff = {name: {c: flags[name][c].astype(float) for c in CONDITIONS} for name in flags}
    boot = []

    def add(desc, diff):
        point, lo, hi = boot_ci(diff, rng)
        boot.append({"comparison": desc, "point": point, "ci_low": lo, "ci_high": hi,
                     "ci_excludes_zero": lo > 0 or hi < 0})

    for cond in CONDITIONS:
        add(f"fusion_max - kitnet_alone [{cond}]", ff["fusion_max"][cond] - ff["kitnet_alone"][cond])
        add(f"fusion_max - timing_alone [{cond}]", ff["fusion_max"][cond] - ff["timing_alone"][cond])
    for name in ("kitnet_alone", "timing_alone", "fusion_max"):
        for cond in MADE_HERE:
            add(f"drop original-{cond} [{name}]", ff[name]["original"] - ff[name][cond])
    pd.DataFrame(boot).to_csv(BOOTSTRAP_PATH, index=False)
    print("\n=== Part F: paired bootstrap 95% CIs (seed 42) ===")
    print(pd.DataFrame(boot).round(4).to_string(index=False))

    # --- Part G: chart ---
    order = table.drop(columns="benign_fpr").sort_values("original", ascending=True)
    y = np.arange(len(order))
    h = 0.16
    fig, ax = plt.subplots(figsize=(11, 7), dpi=160, facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    offsets = np.linspace(2 * h, -2 * h, len(CONDITIONS))
    for off, cond, color in zip(offsets, CONDITIONS, PALETTE):
        ax.barh(y + off, order[cond] * 100, height=h - 0.02, color=color, label=cond)
    ax.set_yticks(y, order.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Detection rate (%) at the frozen 1% false-positive thresholds", color="#52514e")
    ax.set_title("KitNET-aware evasion vs frozen detectors", color="#0b0b0b", loc="left", pad=36)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#e4e3df")
    ax.legend(frameon=False, labelcolor="#0b0b0b", loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(CHART_PATH, facecolor="#fcfcfb")
    print(f"\nSaved {DETECTION_PATH}, {PER_ATTACK_PATH}, {BOOTSTRAP_PATH}, {VALIDITY_PATH}, {CHART_PATH}")


if __name__ == "__main__":
    main()
