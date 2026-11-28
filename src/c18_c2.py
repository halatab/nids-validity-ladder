"""Stage C2: Stage-D recipe on CSE-CIC-IDS2018 VALIDATION ONLY.

Recipe (identical to 2017 Stage D): edge-weighted augmentation, 1 round, logistic
fusion over [S1, S2aug, S3aug]. The attack ENGINE (Builder / FullRelaxedBuilder /
RuleFullRelaxedBuilder / search / repair_np) is reused UNCHANGED from the 2017
modules; only the 2018-specific pieces (KitNET/S2/S3/surrogate/generator, the
build_sample reader, the Level-1 generator seed) are the c18 ones.

Conditions reported (all aimed at the augmented logistic fusion, same base sample,
row-paired), with 1,000-resample seed-42 bootstrap CIs, overall and per attack type:
  A  original                 : base sample, unmodified.
  B  level2_adaptive          : full-relaxed builder (43 mod + bytes + windows,
                                 c18-generator Level-1 seeded), window rule OFF,
                                 200-query adaptive search vs the fusion, +300%.
  C  full_relaxed_ruleON_+0%  : rule-respecting full-relaxed builder, +0%, vs fusion.
  D  full_relaxed_ruleON_+300%: rule-respecting full-relaxed builder, +300%, vs fusion.
Detectors on every condition: fusion, S3aug, S2aug, KitNET (S1), original fusion.

Reads no *_test split (c18_common guards it). Resumable: each heavy stage is
checkpointed to results2018/c18_c2_*; a present checkpoint is loaded, not recomputed.
Modes: smoke | run.
"""
import sys
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier

from step6_checks import any_violation
from step6b_train_gan import Generator

import c18_common as C
import impR_relaxed as R
import impS_regression as S
import impV_validity as V

warnings.filterwarnings("ignore")

SEED = 42
TARGET_FPR = 0.01
N_FOLDS = 5
N_BOOT = 1000
AUG_BUDGET = 1.0
AUG_POOL = 40_000          # train-attack rows drawn for augmentation
N_BENIGN_TREE = 200_000    # benign rows in tree training
LEVEL2_SAMPLE = 10_000
RARE_FLOOR = 5
BENIGN_FPR_N = 50_000      # benign_val rows for thresholds / held-out FPR
SMOKE = False

OUT = C.OUT_DIR
WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
WINS = [WF, WB]
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

# ----- SIMPLEX / selection-rule helpers (verbatim from imp_a345_fusion) --------
SIMPLEX = np.array([(i / 10, j / 10, (10 - i - j) / 10)
                    for i in range(11) for j in range(11 - i)])

def threshold_for(benign_scores):
    return float(np.quantile(benign_scores, 1 - TARGET_FPR, method="higher"))

def fused_g(rule, params, Smat):
    if rule == "max": return Smat.max(axis=1)
    if rule == "weighted": return Smat @ params["w"]
    return params["model"].predict_proba(Smat)[:, 1]

def fit_rule_g(rule, benign, cond_list):
    if rule == "max": return {}
    if rule == "logistic":
        x = np.vstack([benign] + cond_list)
        y = np.r_[np.zeros(len(benign)), np.ones(sum(len(c) for c in cond_list))]
        return {"model": LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=2000).fit(x, y)}
    best = None
    for w in SIMPLEX:
        p = {"w": w}; thr = threshold_for(fused_g("weighted", p, benign))
        det = np.mean([(fused_g("weighted", p, c) > thr).mean() for c in cond_list])
        if best is None or det > best[0]: best = (det, w)
    return {"w": best[1]}

def cross_validate_g(benign, cond_arrays):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    b_folds = list(kf.split(benign)); a_folds = list(kf.split(cond_arrays[0]))
    rows = []
    for rule in ("max", "weighted", "logistic"):
        fdet, ffpr = [], []
        for (btr, bte), (atr, ate) in zip(b_folds, a_folds):
            params = fit_rule_g(rule, benign[btr], [c[atr] for c in cond_arrays])
            thr = threshold_for(fused_g(rule, params, benign[btr]))
            ffpr.append(float((fused_g(rule, params, benign[bte]) > thr).mean()))
            fdet.append(float(np.mean([(fused_g(rule, params, c[ate]) > thr).mean() for c in cond_arrays])))
        rows.append({"rule": rule, "mean_detection": float(np.mean(fdet)), "mean_fpr": float(np.mean(ffpr))})
    cv = pd.DataFrame(rows)
    elig = cv[cv["mean_fpr"] <= TARGET_FPR + 1e-9]
    pf = elig if len(elig) else cv
    return cv, pf.loc[pf["mean_detection"].idxmax(), "rule"]

# ----- bootstrap --------------------------------------------------------------
def boot_ci(flags):
    rng = np.random.default_rng(SEED); n = len(flags); f = flags.astype(float)
    m = np.array([f[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def paired_ci(a, b):
    rng = np.random.default_rng(SEED); a = a.astype(float); b = b.astype(float); n = len(a)
    d = np.array([(a[idx].mean() - b[idx].mean()) for idx in (rng.integers(n, size=n) for _ in range(N_BOOT))])
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

# ----- 2018 Level-1 generator seed (c18 generator = the stable attacker) -------
def level1_seed_2018(raw, I):
    meta = joblib.load(C.GENERATOR_META)
    gcols = meta["columns"]; mod_idx = np.asarray(meta["mod_idx"])
    mod_cols = [gcols[i] for i in mod_idx]
    lo_m = np.asarray(meta["full_lo"], float)[mod_idx]
    span_m = np.asarray(meta["full_span"], float)[mod_idx]; span_m[span_m == 0] = 1.0
    mod_lo_n = np.asarray(meta["benign_mod_lo"], float); mod_hi_n = np.asarray(meta["benign_mod_hi"], float)
    base_mod = raw[:, [I[c] for c in mod_cols]]
    base_norm = (base_mod - lo_m) / span_m
    gen = Generator(len(mod_idx)); gen.load_state_dict(torch.load(C.GENERATOR)); gen.eval()
    torch.manual_seed(SEED)
    with torch.no_grad():
        noise = torch.rand(len(raw), int(meta["noise_dim"]))
        seed = torch.clamp(gen(torch.tensor(base_norm, dtype=torch.float32), noise),
                           torch.tensor(mod_lo_n.astype("float32")),
                           torch.tensor(mod_hi_n.astype("float32"))).numpy().astype("float64")
    return mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed

# ----- 2018 Level-2 stratified sample (build_sample) ---------------------------
def build_sample_2018(cols):
    meta = C.read_split_meta("fusion_val_attack")
    counts = meta["Label"].value_counts(); n = len(meta); parts = []
    for label, c in counts.items():
        k = min(int(c), max(RARE_FLOOR, round(LEVEL2_SAMPLE * c / n)))
        parts.append(meta[meta["Label"] == label].sample(n=k, random_state=SEED))
    ids = set(pd.concat(parts)["row_id"])
    keep = meta["row_id"].isin(ids).to_numpy()
    km = meta[keep].reset_index(drop=True)
    kf = C.read_split("fusion_val_attack", cols).to_numpy("float64")[keep]
    order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    return kf[order], km.iloc[order].reset_index(drop=True)

# ----- edge-weighted augmentation (impD.sample_windows + make_aug_flows) -------
def sample_windows(arr, I, wlo_row, whi_row, p5, rng, edge):
    out = np.zeros((len(arr), 2))
    for k, pcol in ((0, PF), (1, PB)):
        lo = wlo_row[:, k]; hi = whi_row[:, k]
        if not edge:
            out[:, k] = lo + rng.random(len(arr)) * (hi - lo)
        else:
            coin = rng.random(len(arr))
            low_pos = rng.random(len(arr)) * max(p5[k], 1.0)
            val = np.where(coin < 0.34, lo, np.where(coin < 0.67, 0.0, low_pos))
            out[:, k] = np.clip(val, lo, hi)
    return out

def make_aug_flows(train_raw, cols, I, full_lo, full_span, wlo, whi,
                   tcp_lo, tcp_hi, benign_lo, benign_hi, p5, rng):
    wlo_row, whi_row = V.per_row_window_bounds(train_raw, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    frames = []
    for edge in (False, True):
        b = R.make_builder(train_raw, cols, I, full_lo, full_span, wlo, whi)
        D = b.init_D()
        D[:, 22:24] = rng.random((len(train_raw), 2))
        D[:, 24:26] = rng.random((len(train_raw), 2))
        built = b.build(D, AUG_BUDGET)
        built[:, [I[WF], I[WB]]] = sample_windows(train_raw, I, wlo_row, whi_row, p5, rng, edge)
        frames.append(pd.DataFrame(built, columns=cols))
    return pd.concat(frames, ignore_index=True)

def train_trees(aug_df, benign_df, att_df, s2cols, s3cols):
    X2 = pd.concat([benign_df[s2cols], att_df[s2cols], aug_df[s2cols]], ignore_index=True)
    X3 = pd.concat([benign_df[s3cols], att_df[s3cols], aug_df[s3cols]], ignore_index=True)
    y = np.r_[np.zeros(len(benign_df), int), np.ones(len(att_df) + len(aug_df), int)]
    s2 = DecisionTreeClassifier(max_depth=C.TREE_MAX_DEPTH, class_weight="balanced", random_state=SEED).fit(X2, y)
    s3 = DecisionTreeClassifier(max_depth=C.TREE_MAX_DEPTH, class_weight="balanced", random_state=SEED).fit(X3, y)
    return s2, s3

# ----- fusion fit (logistic primary; CV table reported) ------------------------
def fit_fusion_logistic(s2m, s3m, s2i, s3i, benign_entry, tuning):
    def sig(e):
        s2 = s2m.predict_proba(e["feat"][:, s2i])[:, 1]
        s3 = s3m.predict_proba(e["feat"][:, s3i])[:, 1]
        return np.column_stack([e["s1"], s2, s3])
    benign_arr = sig(benign_entry)
    cond_list = [sig(e) for e in tuning.values()]
    cv, chosen = cross_validate_g(benign_arr, cond_list)
    model = fit_rule_g("logistic", benign_arr, cond_list)["model"]
    thr = threshold_for(model.predict_proba(benign_arr)[:, 1])
    return {"rule": "logistic", "params": {"model": model}, "threshold": thr,
            "coef": model.coef_[0], "intercept": float(model.intercept_[0]),
            "cv": cv, "cv_chosen": chosen}

def fused_score(fusion, s1, s2, s3):
    return fusion["params"]["model"].predict_proba(np.column_stack([s1, s2, s3]))[:, 1]

# ----- main -------------------------------------------------------------------
def main():
    global SMOKE, AUG_POOL, N_BENIGN_TREE, BENIGN_FPR_N
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    SMOKE = (mode == "smoke")
    if SMOKE:
        R.QUERIES = 5; AUG_POOL = 400; N_BENIGN_TREE = 2000; BENIGN_FPR_N = 3000

    cols = C.feature_columns(); I = C.build_idx(cols)
    s2cols = list(C.S2_FEATURES); s3cols = list(C.S3B_FEATURES)
    s2i = [I[c] for c in s2cols]; s3i = [I[c] for c in s3cols]

    det = C.C18Detectors(cols, I)   # clean S2/S3 loaded; swapped to aug below

    # benign-train global ranges + TCP-window ranges
    benign_all = C.read_split("benign_train", cols).to_numpy("float64")
    full_lo = benign_all.min(0); full_span = benign_all.max(0) - benign_all.min(0); full_span[full_span == 0] = 1.0
    wlo = benign_all[:, [I[c] for c in WINS]].min(0); whi = benign_all[:, [I[c] for c in WINS]].max(0)
    tcp_lo, tcp_hi, p5, benign_lo, benign_hi = C.benign_window_ranges(cols, I)
    tlog(f"ranges ready; p5 fwd/bwd={p5}")

    # tree-training frames + augmentation pool
    rng = np.random.default_rng(SEED)
    benign_df = C.read_split("benign_train", cols).sample(n=N_BENIGN_TREE, random_state=SEED)
    att_df = C.read_split("timing_train_attack", cols)
    if SMOKE: att_df = att_df.sample(n=2000, random_state=SEED)
    train_raw_all = att_df.to_numpy("float64") if SMOKE else C.read_split("timing_train_attack", cols).to_numpy("float64")
    aug_idx = rng.choice(len(train_raw_all), size=min(len(train_raw_all), AUG_POOL), replace=False)
    train_raw = train_raw_all[aug_idx]

    # ---- augmentation (checkpoint) ----
    AUG_PATH = OUT / ("c18_c2_aug_smoke.parquet" if SMOKE else "c18_c2_aug.parquet")
    if AUG_PATH.exists():
        aug0 = pd.read_parquet(AUG_PATH); tlog(f"aug loaded ({len(aug0):,})")
    else:
        aug0 = make_aug_flows(train_raw, cols, I, full_lo, full_span, wlo, whi,
                              tcp_lo, tcp_hi, benign_lo, benign_hi, p5, rng)
        aug0.to_parquet(AUG_PATH, index=False); tlog(f"aug built + saved ({len(aug0):,})")

    # ---- augmented trees (checkpoint) ----
    S2A = OUT / ("c18_c2_s2aug_smoke.joblib" if SMOKE else "c18_c2_s2aug.joblib")
    S3A = OUT / ("c18_c2_s3aug_smoke.joblib" if SMOKE else "c18_c2_s3aug.joblib")
    if S2A.exists() and S3A.exists():
        s2aug = joblib.load(S2A); s3aug = joblib.load(S3A); tlog("aug trees loaded")
    else:
        s2aug, s3aug = train_trees(aug0, benign_df, att_df, s2cols, s3cols)
        joblib.dump(s2aug, S2A); joblib.dump(s3aug, S3A); tlog("aug trees trained + saved")
    det.s2 = s2aug; det.s2i = s2i; det.s3b = s3aug; det.s3bi = s3i

    # clean (round-0, un-augmented) trees for the "original fusion" baseline
    s2cl = joblib.load(C.S2_CLEAN); s3cl = joblib.load(C.S3B_CLEAN)
    s2ci = [I[c] for c in s2cl.feature_names_in_]; s3ci = [I[c] for c in s3cl.feature_names_in_]

    # ---- validation attack base sample (Level-2 stratified) ----
    base, meta = build_sample_2018(cols)
    if SMOKE: base, meta = base[:300], meta.iloc[:300].reset_index(drop=True)
    base_s1 = det.percentile(det.kitnet(base))
    tlog(f"base sample {len(base):,} rows; kitnet cached")

    # ---- benign_val thresholds + held-out FPR sample ----
    bval = C.read_split("benign_val", cols).to_numpy("float64")
    thr_b = bval[:BENIGN_FPR_N]
    fpr_b = bval[BENIGN_FPR_N:2 * BENIGN_FPR_N] if len(bval) >= 2 * BENIGN_FPR_N else bval[:BENIGN_FPR_N]
    thr_s1 = det.percentile(det.kitnet(thr_b))
    s2aug_thr = threshold_for(s2aug.predict_proba(thr_b[:, s2i])[:, 1])
    s3aug_thr = threshold_for(s3aug.predict_proba(thr_b[:, s3i])[:, 1])
    kit_thr = threshold_for(thr_s1)
    benign_entry = {"feat": thr_b, "s1": thr_s1}
    tlog(f"thresholds set (s2aug {s2aug_thr:.4f} s3aug {s3aug_thr:.4f} kit {kit_thr:.4f})")

    # ---- Level-1 seeded builders (rule-off and rule-on) on the base sample ----
    mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed = level1_seed_2018(base, I)
    wlo_row, whi_row = V.per_row_window_bounds(base, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    fb_free = S.FullRelaxedBuilder(base, cols, I, lo_m, span_m, mod_cols, mod_lo_n, mod_hi_n, wlo, whi, seed)
    fb_rule = V.RuleFullRelaxedBuilder(base, cols, I, lo_m, span_m, mod_cols, mod_lo_n, mod_hi_n,
                                       wlo, whi, seed, win_lo_row=wlo_row, win_hi_row=whi_row)

    # ---- fusion fit (tuning conditions: original + level1 + per-signal attacks) ----
    FUS = OUT / ("c18_c2_fusion_smoke.joblib" if SMOKE else "c18_c2_fusion.joblib")
    if FUS.exists():
        blob = joblib.load(FUS); fusion = blob["fusion"]; orig_fusion = blob["orig_fusion"]
        tlog("fusion loaded")
    else:
        # round-0 aug trees already = s2aug/s3aug; per-signal tuning attacks vs them
        def s2_score(r): return s2aug.predict_proba(r[:, s2i])[:, 1]
        def s3_score(r): return s3aug.predict_proba(r[:, s3i])[:, 1]
        sc_kit = lambda r: det.percentile(det.kitnet(r))
        level1_flows = fb_rule.build(fb_rule.init_D(), budget=0.0)
        tuning = {"original": {"feat": base, "s1": base_s1},
                  "level1": {"feat": level1_flows, "s1": det.percentile(det.kitnet(level1_flows))}}
        targets = [("relaxed_vs_s2", s2_score, False), ("relaxed_vs_s3", s3_score, False),
                   ("relaxed_vs_kitnet", sc_kit, True)]
        if SMOKE: targets = [("relaxed_vs_s3", s3_score, False)]
        for name, scorer, _k in targets:
            tlog(f"tuning attack {name} ...")
            _, fin = R.search(det, scorer, fb_rule, 3.0, _k, name)
            tuning[name] = {"feat": fin, "s1": det.percentile(det.kitnet(fin))}
            tlog(f"tuning attack {name} done")
        fusion = fit_fusion_logistic(s2aug, s3aug, s2i, s3i, benign_entry, tuning)
        orig_fusion = fit_fusion_logistic(s2cl, s3cl, s2ci, s3ci, benign_entry, tuning)
        joblib.dump({"fusion": fusion, "orig_fusion": orig_fusion}, FUS)
        tlog(f"fusion fit (logistic; cv_chosen={fusion['cv_chosen']}, thr {fusion['threshold']:.4f})")
    print("fusion CV:\n", fusion["cv"].to_string(index=False), flush=True)

    # ---- held-out benign FPR for fusion / original fusion ----
    f_s1 = det.percentile(det.kitnet(fpr_b))
    fpr_fusion = float((fused_score(fusion, f_s1, s2aug.predict_proba(fpr_b[:, s2i])[:, 1],
                                    s3aug.predict_proba(fpr_b[:, s3i])[:, 1]) > fusion["threshold"]).mean())
    fpr_orig = float((fused_score(orig_fusion, f_s1, s2cl.predict_proba(fpr_b[:, s2ci])[:, 1],
                                  s3cl.predict_proba(fpr_b[:, s3ci])[:, 1]) > orig_fusion["threshold"]).mean())
    tlog(f"held-out benign FPR: fusion {fpr_fusion:.4f}  orig_fusion {fpr_orig:.4f}")

    # ---- build the four attack condition sets (checkpoint each) ----
    def search_set(name, builder, scorer, budget, needs_k):
        p = OUT / (f"c18_c2_set_{name}{'_smoke' if SMOKE else ''}.npy")
        if p.exists(): tlog(f"set {name} loaded"); return np.load(p)
        tlog(f"searching set {name} ...")
        _, fin = R.search(det, scorer, builder, budget, needs_k, name)
        np.save(p, fin); tlog(f"set {name} done + saved")
        return fin

    def fusion_scorer(r):
        rmse = det.kitnet(r)
        return fused_score(fusion, det.percentile(rmse),
                           s2aug.predict_proba(r[:, s2i])[:, 1], s3aug.predict_proba(r[:, s3i])[:, 1])

    sets = {"A_original": base,
            "B_level2_adaptive": search_set("B_level2", fb_free, fusion_scorer, 3.0, True),
            "C_fullrelaxed_ruleON_0": search_set("C_fr0", fb_rule, fusion_scorer, 0.0, True),
            "D_fullrelaxed_ruleON_300": search_set("D_fr300", fb_rule, fusion_scorer, 3.0, True)}

    # ---- evaluate every detector on every condition (overall + per type) ----
    labels = meta["Label"].to_numpy()
    overall, pertype, paired = [], [], []
    thr_meta = {"fusion": fusion["threshold"], "S3aug": s3aug_thr, "S2aug": s2aug_thr,
                "KitNET": kit_thr, "orig_fusion": orig_fusion["threshold"]}
    for cname, raw in sets.items():
        rmse = det.kitnet(raw); s1 = det.percentile(rmse)
        s2a = s2aug.predict_proba(raw[:, s2i])[:, 1]; s3a = s3aug.predict_proba(raw[:, s3i])[:, 1]
        s2c = s2cl.predict_proba(raw[:, s2ci])[:, 1]; s3c = s3cl.predict_proba(raw[:, s3ci])[:, 1]
        flags = {"fusion": fused_score(fusion, s1, s2a, s3a) > fusion["threshold"],
                 "S3aug": s3a > s3aug_thr, "S2aug": s2a > s2aug_thr, "KitNET": s1 > kit_thr,
                 "orig_fusion": fused_score(orig_fusion, s1, s2c, s3c) > orig_fusion["threshold"]}
        for d, fl in flags.items():
            lo, hi = boot_ci(fl)
            overall.append({"condition": cname, "detector": d, "n": len(fl),
                            "detection": round(float(fl.mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
        for base_d in ("S3aug", "S2aug", "KitNET", "orig_fusion"):
            p, plo, phi = paired_ci(flags["fusion"], flags[base_d])
            paired.append({"condition": cname, "contrast": f"fusion_minus_{base_d}",
                           "diff": round(p, 4), "ci_low": round(plo, 4), "ci_high": round(phi, 4)})
        # validity of the attack set
        passes = float((~any_violation(pd.DataFrame(raw, columns=cols))).mean())
        rviol = float(V.rule_violation(raw, I, tcp_lo, tcp_hi).mean())
        overall.append({"condition": cname, "detector": "_validity", "n": len(raw),
                        "detection": round(passes, 4), "ci_low": round(rviol, 6), "ci_high": None})
        # per attack type
        for lab in np.unique(labels):
            m = labels == lab
            for d, fl in flags.items():
                lo, hi = boot_ci(fl[m]) if m.sum() > 1 else (float("nan"), float("nan"))
                pertype.append({"condition": cname, "Label": lab, "n": int(m.sum()), "detector": d,
                                "detection": round(float(fl[m].mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
        tlog(f"evaluated {cname}: fusion {flags['fusion'].mean():.4f} S3aug {flags['S3aug'].mean():.4f}")

    ov = pd.DataFrame(overall); pt = pd.DataFrame(pertype); pr = pd.DataFrame(paired)
    tag = "_smoke" if SMOKE else ""
    ov.to_csv(OUT / f"c18_c2_overall{tag}.csv", index=False)
    pt.to_csv(OUT / f"c18_c2_pertype{tag}.csv", index=False)
    pr.to_csv(OUT / f"c18_c2_paired{tag}.csv", index=False)

    # ---- primary-criterion preview (validation; the TEST is the one that counts) ----
    fus = ov[(ov.detector == "fusion")][["condition", "detection"]].set_index("condition")["detection"]
    worst_cond = fus.idxmin(); worst = float(fus.min())
    wp = pr[pr.condition == worst_cond].set_index("contrast")
    summary = {
        "mode": mode, "fusion_rule": "logistic", "cv_chosen_rule": fusion["cv_chosen"],
        "fusion_coef": [round(float(x), 4) for x in fusion["coef"]], "fusion_intercept": round(fusion["intercept"], 4),
        "fusion_threshold": round(fusion["threshold"], 4), "orig_fusion_threshold": round(orig_fusion["threshold"], 4),
        "held_out_benign_FPR_fusion": round(fpr_fusion, 4), "held_out_benign_FPR_orig": round(fpr_orig, 4),
        "thresholds": {k: round(v, 4) for k, v in thr_meta.items()},
        "fusion_detection_by_condition": {k: round(float(v), 4) for k, v in fus.items()},
        "worst_condition": worst_cond, "worst_fusion_detection": round(worst, 4),
        "VAL_primary_preview": {
            "worst>=0.80": bool(worst >= 0.80), "benign_FPR<=1.2%": bool(fpr_fusion <= 0.012),
            "noninferior_vs_S3aug(lb>-0.02)": bool(float(wp.loc["fusion_minus_S3aug", "ci_low"]) > -0.02),
            "beats_KitNET(lb>0)": bool(float(wp.loc["fusion_minus_KitNET", "ci_low"]) > 0),
            "beats_S2aug(lb>0)": bool(float(wp.loc["fusion_minus_S2aug", "ci_low"]) > 0),
            "beats_orig_fusion(lb>0)": bool(float(wp.loc["fusion_minus_orig_fusion", "ci_low"]) > 0)},
    }
    import json
    (OUT / f"c18_c2_summary{tag}.txt").write_text(json.dumps(summary, indent=2))
    print("\n=== C2 overall ===\n", ov.to_string(index=False))
    print("\n=== C2 paired (fusion - baseline) ===\n", pr.to_string(index=False))
    print("\n=== C2 summary ===\n", json.dumps(summary, indent=2))
    tlog("C2 done")


if __name__ == "__main__":
    main()
