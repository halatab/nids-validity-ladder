"""Stage B7 (T): the REAL adaptive test. Full relaxed attacker (43 modifiable + bytes +
windows, Level-1 seeded) with the AUGMENTED improved fusion / augmented S3(b) as the SEARCH
target. VALIDATION ONLY; reuses impS_regression / impR_relaxed so the code path is identical.
No test split is read; frozen files untouched; outputs results_improved/ prefix impT_.
"""

import warnings

import joblib
import numpy as np
import pandas as pd

from step6_checks import any_violation

from imp_common import OUT_DIR, SEED, feature_columns, read_split, read_split_meta
import impR_relaxed as R
import impS_regression as S

warnings.filterwarnings("ignore")

QUERIES = R.QUERIES            # 200
N_BOOT = 1000
BUDGETS = (0.0, 3.0)


def fused_with(det, raw, rmse, s3b_model, s3bi, fusion):
    """improved-fusion score using an explicit S3(b) model + fusion params (coef/intercept)."""
    s1 = det.percentile(rmse)
    s2 = det.s2.predict_proba(raw[:, det.s2i])[:, 1]
    s3 = s3b_model.predict_proba(raw[:, s3bi])[:, 1]
    c, b = fusion["coef"], fusion["intercept"]
    return 1.0 / (1.0 + np.exp(-(c[0] * s1 + c[1] * s2 + c[2] * s3 + b)))


def paired_boot(a, b, seed=SEED):
    """paired bootstrap of mean(a)-mean(b) over the same resampled rows."""
    rng = np.random.default_rng(seed)
    a = a.astype(float); b = b.astype(float); n = len(a)
    d = np.array([(a[idx].mean() - b[idx].mean()) for idx in (rng.integers(n, size=n) for _ in range(N_BOOT))])
    return float((a.mean() - b.mean())), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    s = S.setup(); det = s["det"]; cols = s["columns"]; I = s["I"]; base = s["raw_feats"]
    ids = s["meta"]["row_id"].to_numpy()

    orig_s3b = det.s3b; orig_s3bi = list(det.s3bi); orig_fusion = dict(det.fusion_b)
    orig_s3b_thr = s["s3b_thr"]

    s3b_aug = joblib.load(OUT_DIR / "impR_s3b_aug.joblib")
    aug_fusion = R.fit_fusion_b(det, s3b_aug)
    aug_s3bi = [I[c] for c in s3b_aug.feature_names_in_]
    bval = s["bval"]
    aug_s3b_thr = float(np.quantile(
        s3b_aug.predict_proba(bval[list(s3b_aug.feature_names_in_)])[:, 1], 0.99, method="higher"))

    det.s3b = s3b_aug; det.s3bi = aug_s3bi; det.fusion_b = aug_fusion

    mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed = S.level1_seed(base, cols, I)
    fb = S.FullRelaxedBuilder(base, cols, I, lo_m, span_m, mod_cols, mod_lo_n, mod_hi_n,
                              s["wlo"], s["whi"], seed)
    n = len(base)
    queries_per_target = QUERIES * n

    t2, evasion_sets = [], {}
    for budget in BUDGETS:
        _, final = R.search(det, lambda r: det.improved_b(r), fb, budget, True, f"T2_aug+{int(budget*100)}")
        rmse = det.kitnet(final)
        flags_aug = det.improved_b(final, rmse) > aug_fusion["threshold"]
        un = fused_with(det, final, rmse, orig_s3b, orig_s3bi, orig_fusion)
        flags_un = un > orig_fusion["threshold"]
        loA, hiA = R.boot_ci(flags_aug)
        p, dlo, dhi = paired_boot(flags_aug, flags_un)
        t2.append({"target": "augmented_improved_fusion", "budget_pct": int(budget * 100),
                   "detection_aug": round(float(flags_aug.mean()), 4), "ci_low": round(loA, 4), "ci_high": round(hiA, 4),
                   "detection_unaug_same_set": round(float(flags_un.mean()), 4),
                   "paired_aug_minus_unaug": round(p, 4), "paired_ci": f"[{dlo:.4f}, {dhi:.4f}]",
                   "queries_per_row": QUERIES, "total_model_queries": queries_per_target})
        evasion_sets[("improved", int(budget * 100))] = (final, flags_aug)

    t3 = []
    for budget in BUDGETS:
        _, final = R.search(det, lambda r: det.s3b_score(r), fb, budget, False, f"T3_augS3+{int(budget*100)}")
        flags = det.s3b_score(final) > aug_s3b_thr
        lo, hi = R.boot_ci(flags)
        t3.append({"target": "augmented_S3b_alone", "budget_pct": int(budget * 100),
                   "detection": round(float(flags.mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                   "queries_per_row": QUERIES, "total_model_queries": queries_per_target})
        evasion_sets[("s3b", int(budget * 100))] = (final, flags)

    pd.DataFrame(t2).to_csv(OUT_DIR / "impT_t2_vs_aug_fusion.csv", index=False)
    pd.DataFrame(t3).to_csv(OUT_DIR / "impT_t3_vs_aug_s3b.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
