"""Stage B1/B3/B4: evaluate the frozen improved design on 2017 TEST rows.

Checksum-gates both frozen files, scores every condition with the improved design's
three signals (S1 KitNET percentile, S2 improved time-only tree, S3 functional tree),
the original max-rule fusion and the improved logistic fusion, then reports the tables,
paired bootstrap CIs and the pre-registered PASS/FAIL criterion. Nothing is retuned.
"""

import warnings

import joblib
import numpy as np
import pandas as pd

from step6_config import FUNCTIONAL_FEATURES, SPLIT_DIR
from step8_adaptive_config import ADAPTIVE_DIR

from impB_common import (OUT_DIR, improved_fused, improved_signals, load_frozen,
                         original_fusion_max, verify_checksums)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

STEP6_REPAIRED = "results/evasion/adversarial_repaired.parquet"
ADV_SCORES = "results/evasion/adversarial_scores.parquet"
KITNET_SCORES = "results/kitnet_scores.parquet"
VAL_SCORES = OUT_DIR / "imp_val_scores.parquet"

ATTACK_CONDS = ["original", "step6_repaired", "level1", "level2_vs_kitnet",
                "level2_vs_fusionmax", "level2_vs_improved"]
TARGET_FPR = 0.01
N_BOOT = 1000

DETECTION_PATH = OUT_DIR / "impB_detection.csv"
BOOTSTRAP_PATH = OUT_DIR / "impB_bootstrap.csv"
CRITERION_PATH = OUT_DIR / "impB_criterion.csv"


def thr(scores: np.ndarray) -> float:
    return float(np.quantile(scores, 1 - TARGET_FPR, method="higher"))


def main() -> None:
    verify_checksums()
    imp, orig = load_frozen()
    columns = joblib.load(ADAPTIVE_DIR / "level1_meta.joblib")["columns"]
    time_tree = joblib.load("results/timing_time_only_model.joblib")
    net = joblib.load("results/kitnet_model.joblib")

    # --- frozen operating points (validation-derived; not refit on test) ---
    val = pd.read_parquet(VAL_SCORES)
    ben = val[val["condition"] == "benign"]
    single_thr = {"S1": thr(ben["S1"].to_numpy()), "S2": thr(ben["S2"].to_numpy()), "S3": thr(ben["S3"].to_numpy())}
    imp_thr = imp["threshold"]
    orig_max_thr = {d["name"]: d for d in orig["detectors"]}["fusion_max"]["threshold"]
    # sanity: improved fused reconstruction reproduces ~1% FPR on benign_val
    fused_val = improved_fused(ben["S1"].to_numpy(), ben["S2"].to_numpy(), ben["S3"].to_numpy(), imp)
    print(f"[check] improved fused FPR on benign_val = {(fused_val > imp_thr).mean() * 100:.3f}% (expect ~1%)")

    # --- KitNET raw lookups that already exist (reused, not recomputed) ---
    ks = pd.read_parquet(KITNET_SCORES)
    kit_attack = dict(zip(ks[ks.split == "attack_test"]["row_id"], ks[ks.split == "attack_test"]["kitnet_score"]))
    kit_benign = ks[ks.split == "benign_test"][["row_id", "kitnet_score"]]
    adv = pd.read_parquet(ADV_SCORES)
    kit_repaired = dict(zip(adv[adv.condition == "repaired"]["row_id"], adv[adv.condition == "repaired"]["kitnet_score"]))

    def kitnet_compute(df: pd.DataFrame) -> np.ndarray:
        arr = df[columns].to_numpy("float64")
        out = np.empty(len(arr))
        for i, row in enumerate(arr):
            out[i] = net.execute(row)
        return out

    # --- assemble feature frames + KitNET raw per condition ---
    am = pd.read_parquet(SPLIT_DIR / "attack_test_meta.parquet")
    af = pd.read_parquet(SPLIT_DIR / "attack_test.parquet", columns=columns)
    af["row_id"] = am["row_id"].to_numpy(); af["Label"] = am["Label"].to_numpy()

    feats, kit, labels = {}, {}, {}
    feats["original"] = af
    kit["original"] = af["row_id"].map(kit_attack).to_numpy()
    labels["original"] = af["Label"].to_numpy()

    rep = pd.read_parquet(STEP6_REPAIRED)
    feats["step6_repaired"] = rep
    kit["step6_repaired"] = rep["row_id"].map(kit_repaired).to_numpy()
    labels["step6_repaired"] = rep["Label"].to_numpy()

    for cond, path in [("level1", ADAPTIVE_DIR / "level1_adversarial.parquet"),
                       ("level2_vs_kitnet", ADAPTIVE_DIR / "level2_vs_kitnet.parquet"),
                       ("level2_vs_fusionmax", ADAPTIVE_DIR / "level2_vs_fusionmax.parquet"),
                       ("level2_vs_improved", OUT_DIR / "impB_level2_vs_improved.parquet")]:
        df = pd.read_parquet(path)
        feats[cond] = df
        print(f"KitNET scoring {cond} ({len(df):,} rows) ...", flush=True)
        kit[cond] = kitnet_compute(df)
        labels[cond] = df["Label"].to_numpy()

    # benign_test (100k sample) for FPR
    bm = pd.read_parquet(SPLIT_DIR / "benign_test_meta.parquet")
    bf = pd.read_parquet(SPLIT_DIR / "benign_test.parquet", columns=columns)
    bf["row_id"] = bm["row_id"].to_numpy()
    bf = bf.set_index("row_id").loc[kit_benign["row_id"]].reset_index()
    kit_b = kit_benign["kitnet_score"].to_numpy()

    # --- score every condition ---
    def score_all(df, kitnet_raw):
        s1, s2, s3 = improved_signals(df, kitnet_raw, imp)
        return {"S1": s1, "S2": s2, "S3": s3,
                "improved": improved_fused(s1, s2, s3, imp),
                "original_max": original_fusion_max(df, kitnet_raw, orig, time_tree)}

    scores = {c: score_all(feats[c], kit[c]) for c in ATTACK_CONDS}
    benign_scores = score_all(bf, kit_b)

    thresholds = {"S1": single_thr["S1"], "S2": single_thr["S2"], "S3": single_thr["S3"],
                  "original_max": orig_max_thr, "improved": imp_thr}
    detectors = ["S1", "S2", "S3", "original_max", "improved"]

    flags = {d: {c: (scores[c][d] > thresholds[d]) for c in ATTACK_CONDS} for d in detectors}
    detection = {d: {c: float(flags[d][c].mean()) for c in ATTACK_CONDS} for d in detectors}
    fpr = {d: float((benign_scores[d] > thresholds[d]).mean()) for d in detectors}

    table = pd.DataFrame(detection).T[ATTACK_CONDS]
    table["benign_test_fpr"] = pd.Series(fpr)
    table.to_csv(DETECTION_PATH, index_label="detector")
    print("\n=== B1/B3: detection per condition (improved design signals + both fusions) ===")
    print(table.round(4).to_string())

    # --- B3 paired bootstrap: improved - best_single, and improved - original_max ---
    rng = np.random.default_rng(42)

    def boot(a: np.ndarray, b: np.ndarray):
        d = a.astype(float) - b.astype(float); n = len(d)
        means = np.array([d[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)])
        lo, hi = np.percentile(means, [2.5, 97.5])
        return float(d.mean()), float(lo), float(hi)

    best_single = {c: max(["S1", "S2", "S3"], key=lambda s: detection[s][c]) for c in ATTACK_CONDS}
    boot_rows = []
    for c in ATTACK_CONDS:
        bs = best_single[c]
        p, lo, hi = boot(flags["improved"][c], flags[bs][c])
        boot_rows.append({"comparison": "improved - best_single", "condition": c, "best_single": bs,
                          "point": p, "ci_low": lo, "ci_high": hi, "ci_excludes_zero": lo > 0 or hi < 0})
        p, lo, hi = boot(flags["improved"][c], flags["original_max"][c])
        boot_rows.append({"comparison": "improved - original_max", "condition": c, "best_single": "",
                          "point": p, "ci_low": lo, "ci_high": hi, "ci_excludes_zero": lo > 0 or hi < 0})
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(BOOTSTRAP_PATH, index=False)
    print("\n=== B3: paired bootstrap 95% CIs (1,000 resamples, seed 42) ===")
    print(boot_df.round(4).to_string(index=False))

    # --- B4 pre-registered criterion ---
    def ci_low(comp, cond):
        r = boot_df[(boot_df.comparison == comp) & (boot_df.condition == cond)].iloc[0]
        return r["ci_low"]

    c1a = ci_low("improved - best_single", "step6_repaired") > 0      # unaware attacker
    c1b = ci_low("improved - best_single", "level1") > 0              # Level 1 attacker
    c2 = fpr["improved"] <= 0.012
    c3 = detection["improved"]["original"] >= detection[best_single["original"]]["original"] - 0.02
    crit = pd.DataFrame([
        {"criterion": "CI_low(improved - best_single) > 0 on unaware (step6_repaired)", "value": round(ci_low("improved - best_single", "step6_repaired"), 4), "result": "PASS" if c1a else "FAIL"},
        {"criterion": "CI_low(improved - best_single) > 0 on Level 1", "value": round(ci_low("improved - best_single", "level1"), 4), "result": "PASS" if c1b else "FAIL"},
        {"criterion": "improved benign FPR <= 1.2%", "value": round(fpr["improved"], 4), "result": "PASS" if c2 else "FAIL"},
        {"criterion": "clean detection >= best_single - 2pts", "value": round(detection["improved"]["original"] - detection[best_single["original"]]["original"], 4), "result": "PASS" if c3 else "FAIL"},
    ])
    crit.to_csv(CRITERION_PATH, index=False)
    print("\n=== B4: pre-registered criterion (applied literally) ===")
    print(crit.to_string(index=False))
    print(f"\nbest single signal per condition: {best_single}")
    print(f"Saved {DETECTION_PATH.name}, {BOOTSTRAP_PATH.name}, {CRITERION_PATH.name}")


if __name__ == "__main__":
    main()
