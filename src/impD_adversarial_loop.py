"""Stage D: adversarial-training loop for the improved fusion. VALIDATION ONLY; prefix impD_.

S1 = frozen KitNET percentile. S2aug = time-only tree augmented with relaxed-attack TRAIN flows
(+100%). S3aug = functional-no-port tree augmented likewise. The window augmentation is a MIX of
uniform (over the valid per-row range) and EDGE-WEIGHTED draws (-1 only for UDP-like flows, 0, and
values below the benign 5th percentile). Fusion is the improved logistic over [S1,S2aug,S3aug],
selected by the Stage A rule on benign_val + attacks aimed at EACH signal. Then 3 attack-defend
rounds: attack the current fusion (validity-respecting full-relaxed, Level-1 seeded, 200 q/row),
add the TRAIN-attack evasions to the augmentation set, retrain, repeat.

Reads no test split; frozen files untouched; nothing existing is modified. Modes: smoke | run.
"""

import sys
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier

from step3b_timing_classifier import N_BENIGN_TRAIN, RANDOM_STATE, TREE_MAX_DEPTH
from step6_checks import any_violation

from imp_common import OUT_DIR, SEED, read_split, read_split_meta
import imp_a345_fusion as F
import impR_relaxed as R
import impS_regression as S
import impV_validity as V

TARGET_FPR = 0.01
N_FOLDS = 5
_T0 = time.perf_counter()


def tlog(label):
    print(f"[t+{time.perf_counter() - _T0:8.1f}s {datetime.now():%Y-%m-%d %H:%M:%S}] {label}", flush=True)


def round_files(r):
    return {suf: OUT_DIR / f"impD_round{r}_{suf}" for suf in
            ("s2.joblib", "s3.joblib", "fusion.joblib", "extra.parquet", "metrics.csv")}


def round_complete(r):
    return all(p.exists() for p in round_files(r).values())
SIMPLEX = getattr(F, "SIMPLEX", [np.array(w) / 10 for a in range(11) for b in range(11 - a)
                                 for w in [(a, b, 10 - a - b)]])


# -------- generic selection rule (same logic as imp_a345_fusion but any condition set) --------
def fused_g(rule, params, Smat):
    if rule == "max":
        return Smat.max(axis=1)
    if rule == "weighted":
        return Smat @ params["w"]
    return params["model"].predict_proba(Smat)[:, 1]


def fit_rule_g(rule, benign, cond_list):
    if rule == "max":
        return {}
    if rule == "logistic":
        x = np.vstack([benign] + cond_list)
        y = np.r_[np.zeros(len(benign)), np.ones(sum(len(c) for c in cond_list))]
        return {"model": LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=2000).fit(x, y)}
    best = None
    for w in SIMPLEX:
        p = {"w": w}; thr = F.threshold_for(fused_g("weighted", p, benign))
        det = np.mean([(fused_g("weighted", p, c) > thr).mean() for c in cond_list])
        if best is None or det > best[0]:
            best = (det, w)
    return {"w": best[1]}


def cross_validate_g(benign, cond_arrays):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    b_folds = list(kf.split(benign)); a_folds = list(kf.split(cond_arrays[0]))
    rows = []
    for rule in ("max", "weighted", "logistic"):
        fdet, ffpr = [], []
        for (btr, bte), (atr, ate) in zip(b_folds, a_folds):
            params = fit_rule_g(rule, benign[btr], [c[atr] for c in cond_arrays])
            thr = F.threshold_for(fused_g(rule, params, benign[btr]))
            ffpr.append(float((fused_g(rule, params, benign[bte]) > thr).mean()))
            fdet.append(float(np.mean([(fused_g(rule, params, c[ate]) > thr).mean() for c in cond_arrays])))
        rows.append({"rule": rule, "mean_detection": np.mean(fdet), "mean_fpr": np.mean(ffpr)})
    cv = pd.DataFrame(rows)
    elig = cv[cv["mean_fpr"] <= TARGET_FPR + 1e-9]
    pf = elig if len(elig) else cv
    return cv, pf.loc[pf["mean_detection"].idxmax(), "rule"]

warnings.filterwarnings("ignore")

BUDGET_EVAL = (0.0, 3.0)          # report clean + strongest (+300%) each round
AUG_BUDGET = 1.0                  # +100% padding for augmentation flows
N_ROUNDS = 3
VAL_N = None                      # set from build_sample
TRAIN_HARVEST = 10000
QUERIES = R.QUERIES               # 200
N_BOOT = 1000
WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
WINS = [WF, WB]


# ---------------------------------------------------------------- augmentation
def sample_windows(arr, I, wlo_row, whi_row, p5, rng, edge):
    """return (N,2) window values; uniform-valid, or edge-weighted on the low end."""
    out = np.zeros((len(arr), 2))
    for k, pcol in ((0, PF), (1, PB)):
        lo = wlo_row[:, k]; hi = whi_row[:, k]
        if not edge:
            out[:, k] = lo + rng.random(len(arr)) * (hi - lo)
        else:
            coin = rng.random(len(arr))
            low_pos = rng.random(len(arr)) * max(p5[k], 1.0)       # (0, p5]
            val = np.where(coin < 0.34, lo,                        # floor: 0 (TCP) or -1 (UDP)
                           np.where(coin < 0.67, 0.0, low_pos))
            out[:, k] = np.clip(val, lo, hi)
    return out


def make_aug_flows(train_raw, cols, I, full_lo, full_span, wlo, whi,
                   tcp_lo, tcp_hi, benign_lo, benign_hi, p5, rng):
    """D1: padded (+100%) train-attack flows with uniform AND edge-weighted windows."""
    wlo_row, whi_row = V.per_row_window_bounds(train_raw, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    frames = []
    for edge in (False, True):
        b = R.make_builder(train_raw, cols, I, full_lo, full_span, wlo, whi)
        D = b.init_D()
        D[:, 22:24] = rng.random((len(train_raw), 2))          # pad fraction of +100%
        D[:, 24:26] = rng.random((len(train_raw), 2))          # placeholder; windows overwritten
        built = b.build(D, AUG_BUDGET)
        built[:, [I[WF], I[WB]]] = sample_windows(train_raw, I, wlo_row, whi_row, p5, rng, edge)
        frames.append(pd.DataFrame(built, columns=cols))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- trees
def train_trees(aug_df, extra_evasions, benign_s2, benign_s3, att_s2, att_s3, s2cols, s3cols):
    x2 = [benign_s2[s2cols], att_s2[s2cols], aug_df[s2cols]]
    x3 = [benign_s3[s3cols], att_s3[s3cols], aug_df[s3cols]]
    n_attack = len(att_s2) + len(aug_df)
    if extra_evasions is not None and len(extra_evasions):
        x2.append(extra_evasions[s2cols]); x3.append(extra_evasions[s3cols]); n_attack += len(extra_evasions)
    X2 = pd.concat(x2, ignore_index=True); X3 = pd.concat(x3, ignore_index=True)
    y = np.r_[np.zeros(len(benign_s2), int), np.ones(n_attack, int)]
    s2 = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE).fit(X2, y)
    s3 = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE).fit(X3, y)
    return s2, s3


# ---------------------------------------------------------------- fusion fit (selection rule)
def fit_fusion(s2aug, s3aug, s2i, s3i, benign, conds):
    """benign/conds: dict name->{'feat':arr,'s1':arr}. Returns fusion params + threshold + chosen rule."""
    def sig(entry):
        s2 = s2aug.predict_proba(entry["feat"][:, s2i])[:, 1]
        s3 = s3aug.predict_proba(entry["feat"][:, s3i])[:, 1]
        return np.column_stack([entry["s1"], s2, s3])
    benign_arr = sig(benign)
    cond_list = [sig(e) for e in conds.values()]
    cv, chosen = cross_validate_g(benign_arr, cond_list)
    params = fit_rule_g(chosen, benign_arr, cond_list)
    thr = F.threshold_for(fused_g(chosen, params, benign_arr))
    return {"rule": chosen, "params": params, "threshold": thr, "chosen_rule": chosen, "cv": cv}


def fused_score(fusion, s1, s2, s3):
    return fused_g(fusion["rule"], fusion["params"], np.column_stack([s1, s2, s3]))


# ---------------------------------------------------------------- bootstrap
def boot_ci(flags):
    rng = np.random.default_rng(SEED); n = len(flags); f = flags.astype(float)
    m = np.array([f[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_ci(a, b):
    rng = np.random.default_rng(SEED); a = a.astype(float); b = b.astype(float); n = len(a)
    d = np.array([(a[i].mean() - b[i].mean()) for i in (rng.integers(n, size=n) for _ in range(N_BOOT))])
    return float((a.mean() - b.mean())), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    global QUERIES, TRAIN_HARVEST, N_ROUNDS
    s = S.setup(); det = s["det"]; cols = s["columns"]; I = s["I"]
    full_lo, full_span, wlo, whi = s["full_lo"], s["full_span"], s["wlo"], s["whi"]
    s2cols = list(det.s2.feature_names_in_); s2i = [I[c] for c in s2cols]
    s3cols = list(det.s3b.feature_names_in_); s3i = [I[c] for c in s3cols]

    # benign-TCP window range + p5 edge, global benign range
    btr = read_split("benign_train", V.TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
    Itr = {c: i for i, c in enumerate(V.TCP_FLAGS + [WF, WB, PF, PB])}
    tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1)
    tcp_lo = np.zeros(2); tcp_hi = np.zeros(2); p5 = np.zeros(2)
    for k, (w, p) in enumerate(((WF, PF), (WB, PB))):
        sel = tcp_tr & (btr[:, Itr[p]] > 0); v = btr[sel, Itr[w]]
        tcp_lo[k] = v.min(); tcp_hi[k] = v.max(); p5[k] = np.percentile(v, 5)
    benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()

    # validation sample (fusion_val_attack) + its KitNET percentile cache
    base, meta = s["raw_feats"], s["meta"]
    val_ids = meta["row_id"].to_numpy(); val_labels = meta["Label"].to_numpy()
    if mode == "smoke":
        base = base[:300]; val_ids = val_ids[:300]; val_labels = val_labels[:300]
        QUERIES = R.QUERIES = 5; TRAIN_HARVEST = 300; N_ROUNDS = 1
    VAL_N = len(base)

    tlog("setup: base sample + ranges ready")
    # train-attack pool for augmentation + harvest
    train_raw_all = read_split("timing_train_attack", cols).to_numpy("float64")
    rng = np.random.default_rng(SEED)
    aug_idx = rng.choice(len(train_raw_all), size=min(len(train_raw_all), 40000 if mode != "smoke" else 400), replace=False)
    train_raw = train_raw_all[aug_idx]
    harvest_idx = rng.choice(len(train_raw_all), size=min(len(train_raw_all), TRAIN_HARVEST), replace=False)
    harvest_raw = train_raw_all[harvest_idx]

    # frames for tree training
    benign_df = read_split("benign_train", cols).sample(n=N_BENIGN_TRAIN if mode != "smoke" else 2000, random_state=RANDOM_STATE)
    att_df = read_split("timing_train_attack", cols)
    if mode == "smoke":
        att_df = att_df.sample(n=2000, random_state=RANDOM_STATE)

    # ---- D1 initial augmentation ----
    aug0 = make_aug_flows(train_raw, cols, I, full_lo, full_span, wlo, whi,
                          tcp_lo, tcp_hi, benign_lo, benign_hi, p5, rng)
    print(f"D1 augmentation flows: {len(aug0):,} (uniform + edge), p5 fwd/bwd = {p5}", flush=True)
    tlog("D1 augmentation built; train/benign frames loaded")

    # ---- validation attack conditions for the fusion fit (built once vs round-0 signals) ----
    bval_feat = read_split("benign_val", cols).to_numpy("float64")
    val_sc = pd.read_parquet(OUT_DIR / "imp_val_scores.parquet")
    s1_benign = val_sc[val_sc.condition == "benign"]["S1"].to_numpy()
    # align benign_val rows to the imp_val_scores benign order
    bmeta = read_split_meta("benign_val")
    border = pd.Series(np.arange(len(bmeta)), index=bmeta["row_id"].to_numpy())
    s1_benign_full = np.zeros(len(bval_feat))
    s1_benign_full[border.loc[val_sc[val_sc.condition == "benign"]["row_id"]].to_numpy()] = s1_benign
    # simpler: recompute benign_val percentile directly (cheap vs cache alignment)
    s1_benign_full = det.percentile(det.kitnet(bval_feat))

    # Level-1 seeded rule builder for the validation sample
    mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed = S.level1_seed(base, cols, I)
    wlo_row, whi_row = V.per_row_window_bounds(base, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    fb_val = V.RuleFullRelaxedBuilder(base, cols, I, lo_m, span_m, mod_cols, mod_lo_n, mod_hi_n,
                                      s["wlo"], s["whi"], seed, win_lo_row=wlo_row, win_hi_row=whi_row)

    # ---- per-signal tuning attacks (cached for resume; arrays identical across a resume) ----
    TUNING_CACHE = OUT_DIR / "impD_tuning.joblib"
    if mode != "smoke" and TUNING_CACHE.exists():
        blob = joblib.load(TUNING_CACHE)
        tuning = blob["tuning"]; s1_benign_full = blob["s1_benign"]; base_s1 = blob["base_s1"]
        tlog("loaded tuning cache (skipped per-signal tuning attacks)")
    else:
        s2_0, s3_0 = train_trees(aug0, None, benign_df, benign_df, att_df, att_df, s2cols, s3cols)
        det.s2 = s2_0; det.s2i = s2i; det.s3b = s3_0; det.s3bi = s3i
        def s2_score(raw): return s2_0.predict_proba(raw[:, s2i])[:, 1]
        def s3_score(raw): return s3_0.predict_proba(raw[:, s3i])[:, 1]
        sc_kit = lambda raw: det.percentile(det.kitnet(raw))
        tuning = {}
        base_s1 = det.percentile(det.kitnet(base))
        tuning["original"] = {"feat": base, "s1": base_s1}
        tuning["unaware"] = {"feat": pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_unaware.parquet")
                             .set_index("row_id").loc[val_ids][cols].to_numpy("float64")} if mode != "smoke" else None
        tuning["level1"] = {"feat": pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_level1.parquet")
                            .set_index("row_id").loc[val_ids][cols].to_numpy("float64")} if mode != "smoke" else None
        if mode == "smoke":
            tuning = {"original": tuning["original"]}
        for cond in ("unaware", "level1"):
            if cond in tuning and tuning[cond] is not None:
                tuning[cond]["s1"] = det.percentile(det.kitnet(tuning[cond]["feat"]))
        targets = [("relaxed_vs_s2", s2_score, False), ("relaxed_vs_s3", s3_score, False),
                   ("relaxed_vs_kitnet", sc_kit, True)]
        if mode == "smoke":
            targets = [("relaxed_vs_s3", s3_score, False)]
        for name, scorer, needs_k in targets:
            tlog(f"tuning attack {name} ...")
            _, fin = R.search(det, scorer, fb_val, 3.0, needs_k, name)
            tuning[name] = {"feat": fin, "s1": det.percentile(det.kitnet(fin))}
            tlog(f"tuning attack {name} done")
        if mode != "smoke":
            joblib.dump({"tuning": tuning, "s1_benign": s1_benign_full, "base_s1": base_s1}, TUNING_CACHE)
            tlog("saved tuning cache")

    benign_entry = {"feat": bval_feat, "s1": s1_benign_full}

    # harvest builder (train sample), Level-1 seeded + rule
    mod_c_h, lo_h, span_h, mlo_h, mhi_h, seed_h = S.level1_seed(harvest_raw, cols, I)
    wlo_h, whi_h = V.per_row_window_bounds(harvest_raw, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    fb_harvest = V.RuleFullRelaxedBuilder(harvest_raw, cols, I, lo_h, span_h, mod_c_h, mlo_h, mhi_h,
                                          s["wlo"], s["whi"], seed_h, win_lo_row=wlo_h, win_hi_row=whi_h)

    # ---- attack-defend rounds (resumable: skip rounds with a complete checkpoint) ----
    last_done = -1
    for r in range(N_ROUNDS):
        if mode != "smoke" and round_complete(r):
            last_done = r
        else:
            break
    extra = None
    all_metrics = []
    if last_done >= 0:
        extra = pd.read_parquet(round_files(last_done)["extra.parquet"])
        for r in range(last_done + 1):
            all_metrics.append(pd.read_csv(round_files(r)["metrics.csv"]))
        tlog(f"resume: rounds 0..{last_done} complete; resuming at round {last_done + 1}; "
             f"cum augmentation {len(extra):,} evasions")
    start = last_done + 1

    for r in range(start, N_ROUNDS):
        t_round = time.perf_counter()
        s2aug, s3aug = train_trees(aug0, extra, benign_df, benign_df, att_df, att_df, s2cols, s3cols)
        det.s2 = s2aug; det.s2i = s2i; det.s3b = s3aug; det.s3bi = s3i
        tlog(f"round {r}: trees trained")
        fusion = fit_fusion(s2aug, s3aug, s2i, s3i, benign_entry, tuning)
        tlog(f"round {r}: fusion fit (chosen rule {fusion['chosen_rule']}, thr {fusion['threshold']:.4f})")

        # single-signal 1% FPR thresholds on benign_val
        s2_thr = float(np.quantile(s2aug.predict_proba(bval_feat[:, s2i])[:, 1], 0.99, method="higher"))
        s3_thr = float(np.quantile(s3aug.predict_proba(bval_feat[:, s3i])[:, 1], 0.99, method="higher"))

        # clean detection + FPR
        cs1 = base_s1; cs2 = s2aug.predict_proba(base[:, s2i])[:, 1]; cs3 = s3aug.predict_proba(base[:, s3i])[:, 1]
        clean = float((fused_score(fusion, cs1, cs2, cs3) > fusion["threshold"]).mean())
        bs = fused_score(fusion, s1_benign_full, s2aug.predict_proba(bval_feat[:, s2i])[:, 1],
                         s3aug.predict_proba(bval_feat[:, s3i])[:, 1])
        fpr = float((bs > fusion["threshold"]).mean())
        tlog(f"round {r}: clean {clean:.4f} FPR {fpr:.4f}")

        # strongest attack on the fusion (validity-respecting), +300%
        def improved(raw):
            rmse = det.kitnet(raw)
            return fused_score(fusion, det.percentile(rmse),
                               s2aug.predict_proba(raw[:, s2i])[:, 1], s3aug.predict_proba(raw[:, s3i])[:, 1])
        tlog(f"round {r}: attacking fusion ...")
        _, vset = R.search(det, improved, fb_val, 3.0, True, f"round{r}_fusion")
        tlog(f"round {r}: fusion attack done")
        rmse_v = det.kitnet(vset)
        f_imp = improved(vset) > fusion["threshold"]
        f_s2 = (s2aug.predict_proba(vset[:, s2i])[:, 1] > s2_thr)
        f_s3 = (s3aug.predict_proba(vset[:, s3i])[:, 1] > s3_thr)
        p2, lo2, hi2 = paired_ci(f_imp, f_s2)
        p3, lo3, hi3 = paired_ci(f_imp, f_s3)
        ci_i = boot_ci(f_imp)
        round_rows = [
            {"round": r, "detector": "improved_fusion", "detection": round(float(f_imp.mean()), 4),
             "ci_low": round(ci_i[0], 4), "ci_high": round(ci_i[1], 4),
             "clean_detection": round(clean, 4), "benign_FPR": round(fpr, 4),
             "paired_vs_s2aug": f"{p2:+.4f} [{lo2:+.4f},{hi2:+.4f}]",
             "paired_vs_s3aug": f"{p3:+.4f} [{lo3:+.4f},{hi3:+.4f}]"},
            {"round": r, "detector": "S2aug_alone", "detection": round(float(f_s2.mean()), 4),
             "ci_low": round(boot_ci(f_s2)[0], 4), "ci_high": round(boot_ci(f_s2)[1], 4)},
            {"round": r, "detector": "S3aug_alone", "detection": round(float(f_s3.mean()), 4),
             "ci_low": round(boot_ci(f_s3)[0], 4), "ci_high": round(boot_ci(f_s3)[1], 4)},
        ]
        print(f"  improved {f_imp.mean():.4f}  S2aug {f_s2.mean():.4f}  S3aug {f_s3.mean():.4f}  "
              f"clean {clean:.4f} FPR {fpr:.4f}")

        # harvest train evasions vs this fusion, add to augmentation
        def improved_h(raw):
            rmse = det.kitnet(raw)
            return fused_score(fusion, det.percentile(rmse),
                               s2aug.predict_proba(raw[:, s2i])[:, 1], s3aug.predict_proba(raw[:, s3i])[:, 1])
        tlog(f"round {r}: harvesting train evasions ...")
        _, hset = R.search(det, improved_h, fb_harvest, 3.0, True, f"round{r}_harvest")
        h_detect = improved_h(hset) > fusion["threshold"]
        evaded = hset[~h_detect]
        ev_df = pd.DataFrame(evaded, columns=cols)
        extra = ev_df if extra is None else pd.concat([extra, ev_df], ignore_index=True)
        tlog(f"round {r}: harvested {len(ev_df):,} evasions (cum {len(extra):,})")

        # ---- checkpoint this round: models, cumulative augmentation, metrics row ----
        if mode != "smoke":
            rf = round_files(r)
            joblib.dump(s2aug, rf["s2.joblib"]); joblib.dump(s3aug, rf["s3.joblib"])
            joblib.dump(fusion, rf["fusion.joblib"])
            extra.to_parquet(rf["extra.parquet"], index=False)
            pd.DataFrame(round_rows).to_csv(rf["metrics.csv"], index=False)
        all_metrics.append(pd.DataFrame(round_rows))
        tlog(f"round {r}: checkpoint saved ({time.perf_counter() - t_round:.0f}s this round)")

    out = pd.concat(all_metrics, ignore_index=True) if all_metrics else pd.DataFrame()
    out.to_csv(OUT_DIR / "impD_rounds.csv", index=False)
    print("\n=== Stage D: attack-defend rounds ===")
    print(out.to_string(index=False))
    if mode != "smoke":
        joblib.dump({"tcp_lo": tcp_lo, "tcp_hi": tcp_hi, "p5": p5}, OUT_DIR / "impD_meta.joblib")
    print("done")


if __name__ == "__main__":
    main()
