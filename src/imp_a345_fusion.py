"""Stage A3-A5: choose, report and freeze the improved three-signal fusion.

VALIDATION ONLY. The score table (imp_val_scores.parquet) holds S1/S2/S3 for
benign_val and for fusion_val_attack as original / repaired-unaware / repaired-level1.

A3  Three candidates over the three normalised signals:
      - max       : element-wise max of S1,S2,S3 (the original parameter-free rule,
                    generalised to three signals; the reference).
      - weighted  : convex combination (simplex grid, step 0.1).
      - logistic  : logistic regression on [S1,S2,S3].
    One threshold per rule, set at 1% FPR on benign_val. The rule is chosen by the
    FIXED rule: highest mean detection over {original, repaired-unaware, repaired-
    level1} subject to benign FPR <= 1.0%, via 5-fold CV grouped by attack row_id.
A4  Report every signal and every rule: detection per condition, FPR, bootstrap 95%
    CIs (1000 resamples, seed 42). State whether the chosen fusion beats its best
    single member.
A5  Freeze the chosen design (models + params + threshold + KitNET reference) with a
    SHA-256 checksum. No test rows are ever read.
"""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from step3b_timing_classifier import TIMING_FEATURES
from step3c_timing_only_check import SIZE_BASED
from step6_config import FUNCTIONAL_FEATURES

from imp_common import OUT_DIR, SEED, kitnet_reference

ATTACK_CONDS = ["original", "repaired_unaware", "repaired_level1"]
TARGET_FPR = 0.01
N_FOLDS = 5
N_BOOT = 1000
RULES = ["max", "weighted", "logistic"]
TIME_ONLY = [c for c in TIMING_FEATURES if c not in SIZE_BASED]

SCORES_PATH = OUT_DIR / "imp_val_scores.parquet"
CV_PATH = OUT_DIR / "imp_a3_cv_selection.csv"
METRICS_PATH = OUT_DIR / "imp_a4_metrics.csv"
BOOT_PATH = OUT_DIR / "imp_a4_bootstrap.csv"
FROZEN_PATH = OUT_DIR / "imp_fusion_frozen.joblib"
HASH_PATH = OUT_DIR / "imp_fusion_frozen.sha256"
SETTINGS_PATH = OUT_DIR / "imp_fusion_settings.json"

SIMPLEX = np.array([(i / 10, j / 10, (10 - i - j) / 10)
                    for i in range(11) for j in range(11 - i)])


def threshold_for(benign_scores: np.ndarray) -> float:
    return float(np.quantile(benign_scores, 1 - TARGET_FPR, method="higher"))


def fused(rule: str, params: dict, S: np.ndarray) -> np.ndarray:
    if rule == "max":
        return S.max(axis=1)
    if rule == "weighted":
        return S @ params["w"]
    return params["model"].predict_proba(S)[:, 1]


def fit_rule(rule: str, benign: np.ndarray, conds: dict) -> dict:
    """Fit a rule's parameters on training rows (benign + the 3 attack conditions)."""
    if rule == "max":
        return {}
    if rule == "logistic":
        x = np.vstack([benign] + [conds[c] for c in ATTACK_CONDS])
        y = np.r_[np.zeros(len(benign)), np.ones(sum(len(conds[c]) for c in ATTACK_CONDS))]
        model = LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=2000)
        model.fit(x, y)
        return {"model": model}
    # weighted: pick simplex weights maximising mean-3-condition detection at 1% FPR
    best = None
    for w in SIMPLEX:
        p = {"w": w}
        thr = threshold_for(fused("weighted", p, benign))
        det = np.mean([(fused("weighted", p, conds[c]) > thr).mean() for c in ATTACK_CONDS])
        if best is None or det > best[0]:
            best = (det, w)
    return {"w": best[1]}


def mean_detection_and_fpr(rule, params, benign, conds):
    thr = threshold_for(fused(rule, params, benign))
    fpr = float((fused(rule, params, benign) > thr).mean())
    det = {c: float((fused(rule, params, conds[c]) > thr).mean()) for c in ATTACK_CONDS}
    return thr, fpr, det


def load_arrays():
    s = pd.read_parquet(SCORES_PATH)
    cols = ["S1", "S2", "S3"]
    benign = s.loc[s["condition"] == "benign", cols].to_numpy()
    attack_ids = s.loc[s["condition"] == "original", "row_id"].to_numpy()
    conds = {}
    for c in ATTACK_CONDS:
        frame = s.loc[s["condition"] == c].set_index("row_id").loc[attack_ids]
        conds[c] = frame[cols].to_numpy()
    return benign, conds, attack_ids


def cross_validate(benign, conds):
    kf_b = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    kf_a = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    b_folds = list(kf_b.split(benign))
    a_folds = list(kf_a.split(conds["original"]))
    rows = []
    for rule in RULES:
        fold_det, fold_fpr = [], []
        for (b_tr, b_te), (a_tr, a_te) in zip(b_folds, a_folds):
            params = fit_rule(rule, benign[b_tr], {c: conds[c][a_tr] for c in ATTACK_CONDS})
            thr = threshold_for(fused(rule, params, benign[b_tr]))
            fpr = (fused(rule, params, benign[b_te]) > thr).mean()
            det = np.mean([(fused(rule, params, conds[c][a_te]) > thr).mean() for c in ATTACK_CONDS])
            fold_det.append(det); fold_fpr.append(fpr)
        rows.append({"rule": rule, "mean_detection": np.mean(fold_det), "detection_std": np.std(fold_det),
                     "mean_fpr": np.mean(fold_fpr), "fpr_std": np.std(fold_fpr)})
    cv = pd.DataFrame(rows)
    eligible = cv[cv["mean_fpr"] <= TARGET_FPR + 1e-9]
    pick_from = eligible if len(eligible) else cv
    chosen = pick_from.loc[pick_from["mean_detection"].idxmax(), "rule"]
    return cv, chosen


def bootstrap(point_rules, benign, conds, chosen, best_single_col):
    rng = np.random.default_rng(SEED)
    n_b, n_a = len(benign), len(conds["original"])
    keys = {}  # (name, metric) -> list
    single_cols = {"S1": 0, "S2": 1, "S3": 2}

    def record(name, fpr, det):
        keys.setdefault((name, "fpr"), []).append(fpr)
        for c in ATTACK_CONDS:
            keys.setdefault((name, c), []).append(det[c])
        keys.setdefault((name, "mean_detection"), []).append(np.mean([det[c] for c in ATTACK_CONDS]))

    diffs = []
    for _ in range(N_BOOT):
        bi = rng.integers(0, n_b, n_b)
        ai = rng.integers(0, n_a, n_a)
        bb = benign[bi]
        cc = {c: conds[c][ai] for c in ATTACK_CONDS}
        chosen_mean = None; best_single_mean = None
        for rule in RULES:
            p = point_rules[rule]["params"]; thr = point_rules[rule]["threshold"]
            fpr = float((fused(rule, p, bb) > thr).mean())
            det = {c: float((fused(rule, p, cc[c]) > thr).mean()) for c in ATTACK_CONDS}
            record(rule, fpr, det)
            if rule == chosen:
                chosen_mean = np.mean([det[c] for c in ATTACK_CONDS])
        for name, col in single_cols.items():
            thr = point_rules[name]["threshold"]
            fpr = float((bb[:, col] > thr).mean())
            det = {c: float((cc[c][:, col] > thr).mean()) for c in ATTACK_CONDS}
            record(name, fpr, det)
            if name == best_single_col:
                best_single_mean = np.mean([det[c] for c in ATTACK_CONDS])
        diffs.append(chosen_mean - best_single_mean)

    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in keys.items()}
    diff_ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(np.mean(diffs)))
    return ci, diff_ci


def main() -> None:
    benign, conds, attack_ids = load_arrays()
    print(f"Validation rows: {len(benign):,} benign + {len(attack_ids):,} attacks x {len(ATTACK_CONDS)} conditions")

    # --- A3: cross-validated selection ---
    cv, chosen = cross_validate(benign, conds)
    cv.to_csv(CV_PATH, index=False)
    print("\n=== A3: 5-fold CV (grouped by attack row_id), selection rule fixed in advance ===")
    print(cv.round(4).to_string(index=False))
    print(f"CHOSEN fusion rule (highest mean detection, mean FPR <= {TARGET_FPR:.0%}): {chosen}")

    # --- Final fit on the full validation set (params + thresholds frozen here) ---
    point_rules = {}
    for rule in RULES:
        params = fit_rule(rule, benign, conds)
        thr, fpr, det = mean_detection_and_fpr(rule, params, benign, conds)
        point_rules[rule] = {"params": params, "threshold": thr, "fpr": fpr, "detection": det}
    for name, col in {"S1": 0, "S2": 1, "S3": 2}.items():
        thr = threshold_for(benign[:, col])
        det = {c: float((conds[c][:, col] > thr).mean()) for c in ATTACK_CONDS}
        point_rules[name] = {"params": None, "threshold": thr,
                             "fpr": float((benign[:, col] > thr).mean()), "detection": det}

    def mean_det(name):
        return float(np.mean([point_rules[name]["detection"][c] for c in ATTACK_CONDS]))

    best_single = max(["S1", "S2", "S3"], key=mean_det)

    # --- A4: bootstrap CIs ---
    ci, diff_ci = bootstrap(point_rules, benign, conds, chosen, best_single)

    rows = []
    for name in ["S1", "S2", "S3", "max", "weighted", "logistic"]:
        d = point_rules[name]
        row = {"detector": name, "fpr": round(d["fpr"], 4),
               "fpr_ci": f"[{ci[(name,'fpr')][0]:.4f}, {ci[(name,'fpr')][1]:.4f}]"}
        for c in ATTACK_CONDS:
            row[f"det_{c}"] = round(d["detection"][c], 4)
            row[f"det_{c}_ci"] = f"[{ci[(name,c)][0]:.4f}, {ci[(name,c)][1]:.4f}]"
        row["mean_detection"] = round(mean_det(name), 4)
        row["mean_detection_ci"] = f"[{ci[(name,'mean_detection')][0]:.4f}, {ci[(name,'mean_detection')][1]:.4f}]"
        rows.append(row)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_PATH, index=False)

    boot_summary = pd.DataFrame(
        [{"detector": name, "metric": metric, "ci_low": lo, "ci_high": hi}
         for (name, metric), (lo, hi) in ci.items()])
    boot_summary.to_csv(BOOT_PATH, index=False)

    print("\n=== A4: validation metrics (point estimate + 95% bootstrap CI) ===")
    show = ["detector", "fpr", "det_original", "det_repaired_unaware", "det_repaired_level1",
            "mean_detection", "mean_detection_ci"]
    print(metrics[show].to_string(index=False))

    print(f"\nChosen fusion: {chosen}.  Best single member: {best_single} "
          f"(mean detection {mean_det(best_single):.4f}).")
    print(f"Chosen mean detection {mean_det(chosen):.4f}; "
          f"chosen - best_single = {diff_ci[2]:+.4f}  95% CI [{diff_ci[0]:+.4f}, {diff_ci[1]:+.4f}]")
    beats = diff_ci[0] > 0
    print("PLAINLY: the chosen fusion " + ("DOES" if beats else "does NOT")
          + " beat its best single member (95% CI "
          + ("excludes 0, positive)." if beats else "includes 0 or is negative)."))

    # --- A5: freeze ---
    chosen_params = point_rules[chosen]["params"] or {}
    frozen = {
        "seed": SEED, "target_fpr": TARGET_FPR,
        "chosen_rule": chosen,
        "rule_params": {"w": chosen_params.get("w").tolist() if "w" in chosen_params else None,
                        "logistic_coef": (chosen_params["model"].coef_[0].tolist()
                                          if "model" in chosen_params else None),
                        "logistic_intercept": (float(chosen_params["model"].intercept_[0])
                                               if "model" in chosen_params else None)},
        "threshold": point_rules[chosen]["threshold"],
        "signal_order": ["S1_kitnet_percentile", "S2_time_only_tree", "S3_functional_tree"],
        "kitnet_reference": kitnet_reference(),
        "s2_model": joblib.load(OUT_DIR / "imp_s2_time_only.joblib"),
        "s3_model": joblib.load(OUT_DIR / "imp_s3_functional.joblib"),
        "s2_features": TIME_ONLY, "s3_features": FUNCTIONAL_FEATURES,
        "selection_rule": "highest mean detection over {original,repaired_unaware,repaired_level1} "
                          "with benign FPR<=1%, 5-fold CV grouped by attack row_id",
        "best_single_member": best_single,
    }
    joblib.dump(frozen, FROZEN_PATH)
    digest = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
    HASH_PATH.write_text(digest)

    settings = {k: frozen[k] for k in ["seed", "target_fpr", "chosen_rule", "rule_params", "threshold",
                                       "signal_order", "s2_features", "s3_features", "selection_rule",
                                       "best_single_member"]}
    settings["frozen_file_sha256"] = digest
    settings["chosen_minus_best_single_mean_detection"] = {"point": diff_ci[2], "ci": [diff_ci[0], diff_ci[1]]}
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2))
    print(f"\n=== A5: frozen to {FROZEN_PATH.name}, sha256 {digest[:16]}... (no test data inside) ===")


if __name__ == "__main__":
    main()
