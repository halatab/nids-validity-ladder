"""Stage P (validation only): is the functional signal S3 just a Destination-Port lookup?

Retrains S3 three ways on the SAME training data (200k benign_train seed 42 +
timing_train_attack original), rebuilds the improved logistic fusion with each, and
reports detection, importances, port-usage share and per-type losses. S1 (frozen
KitNET percentile) and S2 (Stage A time-only tree) are reused from imp_val_scores.
No test split is ever read (imp_common.read_split guards it). Outputs: results_improved/
with prefix impP_.
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from step3b_timing_classifier import N_BENIGN_TRAIN, RANDOM_STATE, TREE_MAX_DEPTH
from step6_config import FUNCTIONAL_FEATURES

from imp_common import OUT_DIR, SEED, read_split, read_split_meta
from imp_a345_fusion import ATTACK_CONDS, RULES, cross_validate, fit_rule, fused, threshold_for

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

FLAG_COUNTS = [f for f in FUNCTIONAL_FEATURES if f.endswith("Flag Count")]   # the 8 TCP-flag counts
VERSIONS = {
    "a_all34": FUNCTIONAL_FEATURES,
    "b_no_port": [f for f in FUNCTIONAL_FEATURES if f != "Destination Port"],
    "c_no_port_no_flags": [f for f in FUNCTIONAL_FEATURES if f != "Destination Port" and f not in FLAG_COUNTS],
}
N_BOOT = 1000
VAL_SCORES = OUT_DIR / "imp_val_scores.parquet"


def benign_sample(cols):
    return read_split("benign_train", cols).sample(n=N_BENIGN_TRAIN, random_state=RANDOM_STATE)


def train_s3(feats):
    x_b = benign_sample(feats)[feats]
    x_a = read_split("timing_train_attack", feats)
    x = pd.concat([x_b, x_a], ignore_index=True)
    y = np.r_[np.zeros(len(x_b), int), np.ones(len(x_a), int)]
    t = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE)
    t.fit(x, y)
    return t


def condition_functionals():
    """functional-feature frames per validation condition, indexed by row_id."""
    bmeta = read_split_meta("benign_val"); bfeat = read_split("benign_val", FUNCTIONAL_FEATURES)
    bfeat["row_id"] = bmeta["row_id"].to_numpy()
    ameta = read_split_meta("fusion_val_attack"); afeat = read_split("fusion_val_attack", FUNCTIONAL_FEATURES)
    afeat["row_id"] = ameta["row_id"].to_numpy(); afeat["Label"] = ameta["Label"].to_numpy()
    adv_u = pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_unaware.parquet")
    adv_l = pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_level1.parquet")
    return {
        "benign": bfeat.set_index("row_id"),
        "original": afeat.set_index("row_id"),
        "repaired_unaware": adv_u.set_index("row_id"),
        "repaired_level1": adv_l.set_index("row_id"),
    }, afeat.set_index("row_id")["Label"]


def main() -> None:
    val = pd.read_parquet(VAL_SCORES)
    func_frames, attack_labels = condition_functionals()
    all_conds = ["benign"] + ATTACK_CONDS

    # order maps: row_id order of each condition in the val score table
    order = {c: val.loc[val["condition"] == c, "row_id"].to_numpy() for c in all_conds}
    base = {c: val.loc[val["condition"] == c, ["S1", "S2"]].to_numpy() for c in all_conds}

    s3_detection, importance_rows, port_rows, fusion_rows, pertype = [], [], [], [], []
    boot_cache = {}
    rng = np.random.default_rng(SEED)

    cv_chosen = {}
    for vname, feats in VERSIONS.items():
        tree = train_s3(feats)
        joblib.dump(tree, OUT_DIR / f"impP_s3_{vname}.joblib")

        # S3 scores per condition (functional-only -> same values on adv as original)
        s3 = {c: tree.predict_proba(func_frames[c].loc[order[c]][feats])[:, 1] for c in all_conds}

        # ---- S3-alone detection at 1% FPR on benign_val ----
        s3_thr = threshold_for(s3["benign"])
        for c in all_conds:
            s3_detection.append({"version": vname, "signal": "S3_alone", "condition": c,
                                 "threshold": round(s3_thr, 5),
                                 "rate": round(float((s3[c] > s3_thr).mean()), 4)})

        # ---- per-attack-type detection on original ----
        lbl = attack_labels.loc[order["original"]].to_numpy()
        flags_orig = s3["original"] > s3_thr
        for label in pd.unique(lbl):
            m = lbl == label
            pertype.append({"version": vname, "Label": label, "rows": int(m.sum()),
                            "s3_detection": round(float(flags_orig[m].mean()), 4)})

        # ---- rebuilt improved fusion (same recipe + selection rule) ----
        benign_arr = np.column_stack([base["benign"], s3["benign"]])
        conds = {c: np.column_stack([base[c], s3[c]]) for c in ATTACK_CONDS}
        cv, chosen = cross_validate(benign_arr, conds)
        cv_chosen[vname] = chosen
        params = fit_rule("logistic", benign_arr, conds)   # report the logistic fusion explicitly
        thr = threshold_for(fused("logistic", params, benign_arr))
        det = {c: float((fused("logistic", params, conds[c]) > thr).mean()) for c in ATTACK_CONDS}
        fpr = float((fused("logistic", params, benign_arr) > thr).mean())
        boot_cache[vname] = {"benign": benign_arr, "conds": conds, "params": params, "thr": thr}
        row = {"version": vname, "cv_selected_rule": chosen, "fusion": "logistic", "benign_fpr": round(fpr, 4)}
        row.update({f"det_{c}": round(det[c], 4) for c in ATTACK_CONDS})
        row["mean_detection"] = round(float(np.mean(list(det.values()))), 4)
        fusion_rows.append(row)

        # ---- P3: importances + port-usage share (version a detail for all) ----
        imp = pd.Series(tree.feature_importances_, index=feats).sort_values(ascending=False)
        for feat, val_imp in imp.head(10).items():
            importance_rows.append({"version": vname, "feature": feat, "importance": round(float(val_imp), 4)})
        if "Destination Port" in feats:
            dp = feats.index("Destination Port")
            eval_x = pd.concat([func_frames["benign"].loc[order["benign"]][feats],
                                func_frames["original"].loc[order["original"]][feats]], ignore_index=True)
            path = tree.decision_path(eval_x)
            port_nodes = np.where(tree.tree_.feature == dp)[0]
            uses = np.asarray(path[:, port_nodes].sum(axis=1)).ravel() > 0 if len(port_nodes) else np.zeros(len(eval_x), bool)
            att = tree.decision_path(func_frames["original"].loc[order["original"]][feats])
            uses_att = np.asarray(att[:, port_nodes].sum(axis=1)).ravel() > 0 if len(port_nodes) else np.zeros(len(order["original"]), bool)
            port_rows.append({"version": vname, "port_split_nodes": int(len(port_nodes)),
                              "share_all_rows_use_port": round(float(uses.mean()), 4),
                              "share_attack_rows_use_port": round(float(uses_att.mean()), 4)})

    # ---- bootstrap CIs for each version's fusion detection, and a-minus-b/c ----
    def resample():
        bi = rng.integers(0, len(boot_cache["a_all34"]["benign"]), len(boot_cache["a_all34"]["benign"]))
        ai = rng.integers(0, len(order["original"]), len(order["original"]))
        return bi, ai

    def det_vec(vname, c, ai):
        bc = boot_cache[vname]
        return (fused("logistic", bc["params"], bc["conds"][c][ai]) > bc["thr"]).astype(float)

    ci = {}
    diff = {("a_all34", "b_no_port"): {c: [] for c in ATTACK_CONDS},
            ("a_all34", "c_no_port_no_flags"): {c: [] for c in ATTACK_CONDS}}
    det_samples = {v: {c: [] for c in ATTACK_CONDS} for v in VERSIONS}
    for _ in range(N_BOOT):
        _, ai = resample()
        for v in VERSIONS:
            for c in ATTACK_CONDS:
                det_samples[v][c].append(det_vec(v, c, ai).mean())
        for (v1, v2) in diff:
            for c in ATTACK_CONDS:
                diff[(v1, v2)][c].append(det_vec(v1, c, ai).mean() - det_vec(v2, c, ai).mean())
    for v in VERSIONS:
        for c in ATTACK_CONDS:
            s = det_samples[v][c]
            ci[(v, c)] = (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))

    # ---- attach CIs to fusion table ----
    for row in fusion_rows:
        v = row["version"]
        for c in ATTACK_CONDS:
            lo, hi = ci[(v, c)]
            row[f"det_{c}_ci"] = f"[{lo:.4f}, {hi:.4f}]"

    # ---- save ----
    pd.DataFrame(s3_detection).to_csv(OUT_DIR / "impP_s3_detection.csv", index=False)
    pd.DataFrame(fusion_rows).to_csv(OUT_DIR / "impP_fusion_metrics.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(OUT_DIR / "impP_importances.csv", index=False)
    pd.DataFrame(port_rows).to_csv(OUT_DIR / "impP_port_usage.csv", index=False)
    pt = pd.DataFrame(pertype)
    a_det = pt[pt.version == "a_all34"].set_index("Label")
    b_det = pt[pt.version == "b_no_port"].set_index("Label")["s3_detection"]
    loss_df = pd.DataFrame({
        "Label": a_det.index,
        "rows": a_det["rows"].to_numpy(),
        "s3_det_a": a_det["s3_detection"].to_numpy(),
        "s3_det_b_no_port": b_det.reindex(a_det.index).to_numpy(),
    })
    loss_df["drop_a_minus_b"] = (loss_df["s3_det_a"] - loss_df["s3_det_b_no_port"]).round(4)
    loss_df = loss_df.sort_values("drop_a_minus_b", ascending=False)
    loss_df.to_csv(OUT_DIR / "impP_pertype_loss.csv", index=False)

    # ---- print ----
    print("=== P1: S3 versions ===")
    for v, f in VERSIONS.items():
        print(f"  {v}: {len(f)} features");
    print(f"  TCP-flag-count features removed in (c): {FLAG_COUNTS}")

    print("\n=== P2: S3-alone detection at 1% FPR (benign_val threshold) ===")
    print(pd.DataFrame(s3_detection).pivot(index="condition", columns="version", values="rate").to_string())

    print("\n=== P2: improved logistic fusion rebuilt per S3 version (CV-selected rule shown) ===")
    show = ["version", "cv_selected_rule", "benign_fpr", "det_original", "det_original_ci",
            "det_repaired_unaware", "det_repaired_level1", "mean_detection"]
    print(pd.DataFrame(fusion_rows)[show].to_string(index=False))

    print("\n=== P3: top-10 importances, version a_all34 ===")
    ia = pd.DataFrame(importance_rows)
    print(ia[ia.version == "a_all34"][["feature", "importance"]].to_string(index=False))
    print("\n=== P3: Destination-Port usage share ===")
    print(pd.DataFrame(port_rows).to_string(index=False))
    print("\n=== P3: per-attack-type S3 detection drop when port removed (a - b), top ===")
    print(loss_df.head(12).to_string(index=False))

    print("\n=== fusion detection drop without port/flags (a - version), 95% CI ===")
    for (v1, v2) in diff:
        for c in ATTACK_CONDS:
            s = diff[(v1, v2)][c]
            print(f"  {v1} - {v2} [{c}]: {np.mean(s):+.4f}  [{np.percentile(s,2.5):+.4f}, {np.percentile(s,97.5):+.4f}]")


if __name__ == "__main__":
    main()
