"""Stage N2: adversarial retraining on CONSISTENT flows (extended checker in loop).
VALIDATION/TRAIN rows only; NO test. Hashes of all new models + aug sets saved BEFORE eval.
Harvest H0+H2 (200q,+300%,relaxed set, ExtBuilder) vs tree AND fusion of design seeds (42,1-4)
on TRAIN rows -> evaders -> A3 -> retrain hardened tree+fusion per eval seed {5..9}. Evaluate on
eval seeds with ExtBuilder: H0,H2,H3 CMA-ES(123), 200q + 1000q subsample. args: ds mode
"""
import hashlib, json, shutil, sys, time, warnings
from datetime import datetime
import joblib, numpy as np, pandas as pd
HERE = __import__("os").path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN as N
import impV_validity as V
import impR_relaxed as R
import he_attackers as HE
from step3b_timing_classifier import N_BENIGN_TRAIN
DESIGN_SEEDS = [42, 1, 2, 3, 4]; EVAL_SEEDS = [5, 6, 7, 8, 9]
ASEED = 42; CMASEED = 123; N3000 = 3000; HARVEST_N = 3000
WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB; WINS = [WF, WB]
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
    mode = sys.argv[2] if len(sys.argv) > 2 else "run"
    smoke = (mode == "smoke")
    q, n3, nben = (6, 300, 2000) if smoke else (200, N3000, N_BENIGN_TRAIN)
    q1k = 30 if smoke else 1000
    harvN = 300 if smoke else HARVEST_N
    sub_n = 100 if smoke else 400
    sfx = "_smoke" if smoke else ""; sm = "sm_" if smoke else ""
    dseeds = DESIGN_SEEDS[:2] if smoke else DESIGN_SEEDS
    eseeds = EVAL_SEEDS[:2] if smoke else EVAL_SEEDS
    _OPENED = set()

    if ds == "2017":
        import imp_common as CM
        from imp_common import OUT_DIR
        import impS_regression as S
        import impD_adversarial_loop as Dmod
        OUT = OUT_DIR; pre = "impN2"
        cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        rs = CM.read_split; rsm = CM.read_split_meta
        det = R.Detectors(cols, I)
        s2obj = joblib.load(OUT / "impD_round2_s2.joblib"); s2cols = list(s2obj.feature_names_in_)
        s3cols = list(joblib.load(OUT / "impF_s3.joblib").feature_names_in_)
        s2i = [I[c] for c in s2cols]; s3i = [I[c] for c in s3cols]
        A2full = pd.read_parquet(OUT / "impF_A2.parquet")
        aug0 = A2full.iloc[:80000].reset_index(drop=True); A2_extra = A2full.iloc[80000:].reset_index(drop=True)
        att_df = rs("timing_train_attack", cols); _OPENED.add("timing_train_attack")
        if smoke: att_df = att_df.sample(n=2000, random_state=42)
        blob = joblib.load(OUT / "impD_tuning.joblib"); tuning0 = blob["tuning"]; s1_benign_full = blob["s1_benign"]
        base_tun = tuning0["original"]["feat"]
        fused = Dmod.fused_score
        level1 = lambda bb: S.level1_seed(bb, cols, I)
        design_s3 = lambda s: joblib.load(OUT / f"impH2_s3_seed{s}.joblib")
        design_fus = lambda s: joblib.load(OUT / f"impH2_fusion_seed{s}.joblib")
        bval = rs("benign_val", cols).to_numpy("float64"); _OPENED.add("benign_val"); half = min(len(bval) // 2, 100000)
        bslice = bval[half:2 * half] if len(bval) >= 2 * half else bval[half:]
        benign_entry = {"feat": bval[:half], "s1": s1_benign_full[:half]}
        benign = rs("benign_train", cols).to_numpy("float64"); _OPENED.add("benign_train")
        wlo = benign[:, [I[c] for c in WINS]].min(0); whi = benign[:, [I[c] for c in WINS]].max(0)
        btr = rs("benign_train", V.TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
        Itr = {c: i for i, c in enumerate(V.TCP_FLAGS + [WF, WB, PF, PB])}
        tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1)
        tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
        for k, (w, p) in enumerate(((WF, PF), (WB, PB))):
            sel = tcp_tr & (btr[:, Itr[p]] > 0); v = btr[sel, Itr[w]]; tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
        benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()
        def make_rule(bb):
            mc, lo_m, span_m, mlo, mhi, seed = level1(bb)
            wlr, whr = V.per_row_window_bounds(bb, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
            return N.ExtBuilder(bb, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed, win_lo_row=wlr, win_hi_row=whr)
        def make_fusion(name, s3_obj):
            pt = OUT / f"{pre}_{sm}{name}_tune.npy"
            def s3s(raw): return s3_obj.predict_proba(raw[:, s3i])[:, 1]
            if pt.exists(): fin_ts3 = np.load(pt)
            else:
                R.QUERIES = q; _, fin_ts3 = R.search(det, s3s, make_rule(base_tun), 3.0, False, f"tune_{name}"); np.save(pt, fin_ts3)
            tuning = dict(tuning0); tuning["relaxed_vs_s3"] = {"feat": fin_ts3, "s1": det.percentile(det.kitnet(fin_ts3))}
            fusion = Dmod.fit_fusion(s2obj, s3_obj, s2i, s3i, benign_entry, tuning)
            s3_thr = float(np.quantile(s3_obj.predict_proba(bval[:half, s3i])[:, 1], 0.99, method="higher"))
            return fusion, s3_thr
        def train_tree(seed, a3_extra):
            bdf = rs("benign_train", cols).sample(n=nben, random_state=seed)
            Dmod.RANDOM_STATE = seed; Dmod.SEED = seed
            _s2, s3 = Dmod.train_trees(aug0, a3_extra, bdf, bdf, att_df, att_df, s2cols, s3cols)
            return s3
        def assemble_A3(new_ev):
            extra = pd.concat([A2_extra, new_ev], ignore_index=True)
            full = pd.concat([aug0, extra], ignore_index=True)
            return full, extra
    else:
        import c18_common as C, c18_c2 as C2
        OUT = C.OUT_DIR; pre = "c18_n2"
        cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        rs = C.read_split; rsm = C.read_split_meta
        det = C.C18Detectors(cols, I)
        s2obj = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2obj
        s2cols = list(s2obj.feature_names_in_); s3cols = list(joblib.load(OUT / "c18_f_s3.joblib").feature_names_in_)
        s2i = [I[c] for c in s2cols]; s3i = [I[c] for c in s3cols]; det.s2i = s2i
        A2 = pd.read_parquet(OUT / "c18_f_A2.parquet")
        att_df = rs("timing_train_attack", cols); _OPENED.add("timing_train_attack")
        if smoke: att_df = att_df.sample(n=2000, random_state=42)
        BENIGN_FPR_N = 50_000
        bval = rs("benign_val", cols).to_numpy("float64"); _OPENED.add("benign_val")
        thr_b = bval[:BENIGN_FPR_N]; bslice = bval[BENIGN_FPR_N:2 * BENIGN_FPR_N] if len(bval) >= 2 * BENIGN_FPR_N else bval[BENIGN_FPR_N:]
        fused = C2.fused_score
        level1 = lambda bb: (lambda t: (list(t[0]),) + tuple(t[1:]))(C2.level1_seed_2018(bb, I))
        design_s3 = lambda s: joblib.load(OUT / f"c18_h2_s3_seed{s}.joblib")
        design_fus = lambda s: joblib.load(OUT / f"c18_h2_fusion_seed{s}.joblib")
        tcp_lo, tcp_hi, p5, benign_lo, benign_hi = C.benign_window_ranges(cols, I)
        benign = rs("benign_train", cols).to_numpy("float64"); _OPENED.add("benign_train")
        wlo = benign[:, [I[c] for c in WINS]].min(0); whi = benign[:, [I[c] for c in WINS]].max(0)
        def make_rule(bb):
            mc, lo_m, span_m, mlo, mhi, seed = level1(bb)
            wlr, whr = V.per_row_window_bounds(bb, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
            return N.ExtBuilder(bb, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed, win_lo_row=wlr, win_hi_row=whr)
        C2.SEED = 42; base_tun, _ = C2.build_sample_2018(cols)
        if smoke: base_tun = base_tun[:300]
        rt = make_rule(base_tun); level1_flows = rt.build(rt.init_D(), budget=0.0)
        rel_s2 = np.load(OUT / "c18_f_tune_relaxed_vs_s2.npy"); rel_kit = np.load(OUT / "c18_f_tune_relaxed_vs_kitnet.npy")
        if smoke: rel_s2 = rel_s2[:300]; rel_kit = rel_kit[:300]
        tuning_fixed = {"original": {"feat": base_tun, "s1": det.percentile(det.kitnet(base_tun))},
                        "level1": {"feat": level1_flows, "s1": det.percentile(det.kitnet(level1_flows))},
                        "relaxed_vs_s2": {"feat": rel_s2, "s1": det.percentile(det.kitnet(rel_s2))},
                        "relaxed_vs_kitnet": {"feat": rel_kit, "s1": det.percentile(det.kitnet(rel_kit))}}
        benign_entry = {"feat": thr_b, "s1": det.percentile(det.kitnet(thr_b))}
        def make_fusion(name, s3_obj):
            pt = OUT / f"{pre}_{sm}{name}_tune.npy"
            def s3s(raw): return s3_obj.predict_proba(raw[:, s3i])[:, 1]
            if pt.exists(): fin_ts3 = np.load(pt)
            else:
                R.QUERIES = q; _, fin_ts3 = R.search(det, s3s, make_rule(base_tun), 3.0, False, f"tune_{name}"); np.save(pt, fin_ts3)
            tuning = dict(tuning_fixed); tuning["relaxed_vs_s3"] = {"feat": fin_ts3, "s1": det.percentile(det.kitnet(fin_ts3))}
            fusion = C2.fit_fusion_logistic(s2obj, s3_obj, s2i, s3i, benign_entry, tuning)
            s3_thr = C2.threshold_for(s3_obj.predict_proba(thr_b[:, s3i])[:, 1])
            return fusion, s3_thr
        def train_tree(seed, a3frame):
            bdf = rs("benign_train", cols).sample(n=nben, random_state=seed)
            C2.SEED = seed
            _s2, s3 = C2.train_trees(a3frame, bdf, att_df, s2cols, s3cols)
            return s3
        def assemble_A3(new_ev):
            full = pd.concat([A2, new_ev], ignore_index=True)
            return full, full

    free0 = shutil.disk_usage("C:/").free / 1e9; tlog(f"{ds} free {free0:.2f} GB; q={q} harvN={harvN}")
    if free0 < 3.0: print("ABORT <3GB"); return

    # eval rows (stratified seed 42)
    meta_all = rsm("fusion_val_attack"); _OPENED.add("fusion_val_attack_meta")
    c = meta_all["Label"].value_counts(); n = len(meta_all); parts = []
    for lab, cc in c.items(): parts.append(meta_all[meta_all["Label"] == lab].sample(n=min(int(cc), max(5, round(n3 * cc / n))), random_state=ASEED))
    ids = set(pd.concat(parts)["row_id"]); keep = meta_all["row_id"].isin(ids).to_numpy()
    km = meta_all[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    base = rs("fusion_val_attack", cols).to_numpy("float64")[keep][order]; _OPENED.add("fusion_val_attack")
    labels = km.iloc[order]["Label"].to_numpy()
    s1_base = det.percentile(det.kitnet(base)); s1_fpr = det.percentile(det.kitnet(bslice))
    tlog(f"eval rows {len(base)} fpr rows {len(bslice)}")

    def scorers(s3_obj, fusion, s3_thr):
        def fus(raw):
            s1 = det.percentile(det.kitnet(raw))
            return fused(fusion, s1, s2obj.predict_proba(raw[:, s2i])[:, 1], s3_obj.predict_proba(raw[:, s3i])[:, 1])
        def s3s(raw): return s3_obj.predict_proba(raw[:, s3i])[:, 1]
        return fus, s3s

    # ===== HARVEST H0+H2 vs design tree+fusion on TRAIN rows =====
    train_all = rs("timing_train_attack", cols).to_numpy("float64")
    hidx = np.random.default_rng(ASEED).choice(len(train_all), size=min(len(train_all), harvN), replace=False)
    harvest_raw = train_all[hidx]
    evf = []
    for s in dseeds:
        s3_s = design_s3(s); fb = design_fus(s); fus_s = fb["fusion"]; thr_s3 = float(fb["s3_threshold"])
        fsc, ssc = scorers(s3_s, fus_s, thr_s3)
        for target, scorer, thr in (("fusion", fsc, fus_s["threshold"]), ("s3", ssc, thr_s3)):
            for atk in ("H0", "H2"):
                p = OUT / f"{pre}_{sm}harv_s{s}_{target}_{atk}.npy"
                if p.exists(): fin = np.load(p)
                else:
                    tlog(f"harvest s{s} {target} {atk}")
                    if atk == "H0":
                        R.QUERIES = q; _, fin = R.search(det, scorer, make_rule(harvest_raw), 3.0, target == "fusion", f"harv_s{s}_{target}_{atk}")
                    else:
                        fin = HE.de_search(det, scorer, make_rule(harvest_raw), 3.0, f"harv_s{s}_{target}_{atk}", q, seed=ASEED)
                    np.save(p, fin)
                ev = fin[scorer(fin) <= thr]
                if len(ev): evf.append(pd.DataFrame(ev, columns=cols))
                tlog(f"  s{s} {target} {atk}: {len(ev)}/{len(fin)} evade")
    new_ev = pd.concat(evf, ignore_index=True).drop_duplicates() if evf else pd.DataFrame(columns=cols)
    A3_save, train_arg = assemble_A3(new_ev)
    A3_path = OUT / f"{pre}_A3{sfx}.parquet"; A3_save.to_parquet(A3_path, index=False)
    tlog(f"A3 saved; new evaders {len(new_ev)}; A3 total {len(A3_save)}")

    # ===== RETRAIN + HASH (before eval) =====
    hashes = {A3_path.name: sha256(A3_path)}; models = {}
    for s in eseeds:
        tp = OUT / f"{pre}_s3_seed{s}{sfx}.joblib"; fp = OUT / f"{pre}_fusion_seed{s}{sfx}.joblib"
        if tp.exists() and fp.exists():
            s3_s = joblib.load(tp); fbb = joblib.load(fp); fusion_s = fbb["fusion"]; thr_s = float(fbb["s3_threshold"])
        else:
            s3_s = train_tree(s, train_arg); fusion_s, thr_s = make_fusion(f"s{s}", s3_s)
            joblib.dump(s3_s, tp); joblib.dump({"fusion": fusion_s, "s3_threshold": thr_s, "seed": s, "trained_on": "A3_ext"}, fp)
        hashes[tp.name] = sha256(tp); hashes[fp.name] = sha256(fp); models[s] = (s3_s, fusion_s, thr_s)
        tlog(f"retrained seed {s}")
    (OUT / f"{pre}_hashes{sfx}.txt").write_text(json.dumps(hashes, indent=2)); tlog("HASHES SAVED (pre-eval)")

    # ===== EVAL with ExtBuilder =====
    def attack(tag, scorer, atk, needs_kit, qq, rows):
        p = OUT / f"{pre}_{sm}{tag}_q{qq}.npy"
        if p.exists(): return np.load(p)
        if atk == "H0":
            R.QUERIES = qq; _, fin = R.search(det, scorer, make_rule(rows), 3.0, needs_kit, tag)
        elif atk == "H2":
            fin = HE.de_search(det, scorer, make_rule(rows), 3.0, tag, qq, seed=ASEED)
        else:
            fin = HE.cma_search(det, scorer, make_rule(rows), 3.0, tag, qq, seed=CMASEED)
        np.save(p, fin); return fin

    sub = base[:sub_n]; records = []; func_pool = []
    for s in eseeds:
        s3_s, fusion_s, thr_s = models[s]; fsc, ssc = scorers(s3_s, fusion_s, thr_s)
        fthr = fusion_s["threshold"]
        def fflags(raw):
            s1 = det.percentile(det.kitnet(raw)); return fused(fusion_s, s1, s2obj.predict_proba(raw[:, s2i])[:, 1], s3_s.predict_proba(raw[:, s3i])[:, 1]) > fthr
        def sflags(raw): return s3_s.predict_proba(raw[:, s3i])[:, 1] > thr_s
        rec = {"seed": s, "fusion_rule": fusion_s["rule"],
               "FPR_fusion": round(float(fflags(bslice).mean()), 4), "FPR_s3": round(float(sflags(bslice).mean()), 4),
               "clean_fusion": round(float(fflags(base).mean()), 4), "clean_s3": round(float(sflags(base).mean()), 4)}
        for atk in ("H0", "H2", "H3"):
            ff = attack(f"s{s}_fusion_{atk}", fsc, atk, True, q, base)
            sf = attack(f"s{s}_s3_{atk}", ssc, atk, False, q, base)
            rec[f"fusion_{atk}"] = round(float(fflags(ff).mean()), 4); rec[f"s3_{atk}"] = round(float(sflags(sf).mean()), 4)
            if atk == "H2":
                m = ~fflags(ff); func_pool.append((ff[m], labels[m]))
        for atk in ("H0", "H2", "H3"):
            ff = attack(f"s{s}_fusion_{atk}_sub", fsc, atk, True, q1k, sub)
            rec[f"fusion_{atk}_1kq"] = round(float(fflags(ff).mean()), 4)
        for atk in ("H2", "H3"):
            rec[f"fusion_{atk}_drop"] = round(rec["fusion_H0"] - rec[f"fusion_{atk}"], 4)
            rec[f"s3_{atk}_drop"] = round(rec["s3_H0"] - rec[f"s3_{atk}"], 4)
        drops = [rec[k] for k in rec if k.endswith("_drop")]
        rec["FAIL>0.10"] = bool(max(drops) > 0.10) if drops else False
        records.append(rec); tlog(f"[s{s}] clean {rec['clean_fusion']} H2 {rec['fusion_H2']} H3 {rec['fusion_H3']} 1kqH2 {rec['fusion_H2_1kq']} FAIL {rec['FAIL>0.10']}")

    df = pd.DataFrame(records); df.to_csv(OUT / f"{pre}_eval{sfx}.csv", index=False)
    def agg(ms):
        o = {}
        for m in ms:
            if m in df and df[m].notna().any():
                v = df[m].dropna(); o[m] = {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0, "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
        return o
    mets = ["clean_fusion", "clean_s3", "FPR_fusion", "FPR_s3", "fusion_H0", "fusion_H2", "fusion_H3", "s3_H0", "s3_H2", "s3_H3",
            "fusion_H2_drop", "fusion_H3_drop", "s3_H2_drop", "s3_H3_drop", "fusion_H0_1kq", "fusion_H2_1kq", "fusion_H3_1kq"]

    # functional check
    if func_pool and sum(len(f) for f, _ in func_pool):
        fp_feat = np.vstack([f for f, _ in func_pool]); fp_lab = np.concatenate([l for _, l in func_pool])
    else:
        fp_feat = np.empty((0, len(cols))); fp_lab = np.array([])
    def fdist(col):
        if not len(fp_feat): return {}
        v = fp_feat[:, I[col]]; return {"median": round(float(np.median(v)), 3), "mean": round(float(v.mean()), 3), "p10": round(float(np.quantile(v, .1)), 3), "p90": round(float(np.quantile(v, .9)), 3)}
    zf = ((fp_feat[:, I["Fwd Packet Length Mean"]] <= 0.5) | (fp_feat[:, I["Total Length of Fwd Packets"]] <= 0.5)) if len(fp_feat) else np.array([])
    by_type = {}
    for lab in (np.unique(fp_lab) if len(fp_lab) else []):
        m = fp_lab == lab; z = float(zf[m].mean()); by_type[str(lab)] = {"n_evaders": int(m.sum()), "zero_fwd_payload_share": round(z, 3), "flag_unable_to_carry": bool(z >= 0.90)}
    functional = {"n_evasion_flows": int(len(fp_feat)), "zero_fwd_payload_share_overall": round(float(zf.mean()), 3) if len(zf) else None,
                  "changed_feature_dist": {cc: fdist(cc) for cc in ["Fwd Packet Length Mean", "Total Length of Fwd Packets", "Flow Duration", "Total Fwd Packets", "Total Backward Packets"]},
                  "by_attack_type": by_type, "types_evaded_only_by_noncarrying": [t for t, d in by_type.items() if d["flag_unable_to_carry"]]}

    fails = [{"seed": r["seed"]} for _, r in df.iterrows() if r["FAIL>0.10"]]
    free = shutil.disk_usage("C:/").free / 1e9
    assert not any("_test" in x for x in _OPENED), "TEST SPLIT"
    summary = {"dataset": ds, "mode": mode, "design_seeds": dseeds, "eval_seeds": eseeds, "harvest_N": harvN,
               "harvest_attackers": ["H0", "H2"], "eval_attackers": ["H0", "H2", "H3cma123"], "q": q, "q1k": q1k,
               "note": "extended checker (ExtBuilder) in harvest AND eval; hardened tree+fusion RETRAINED on A3_ext; "
                       "frozen S2+KitNET reused; harvest on 3000 train rows (Stage I used 10000).",
               "new_evaders_added": int(len(new_ev)), "hashes_file": f"{pre}_hashes{sfx}.txt", "hashes": hashes,
               "per_seed": records, "aggregate": agg(mets), "FAILURE_criterion": "any attacker drop from clean>0.10 (here drop vs H0)",
               "failures": fails, "FAILURE_any": bool(len(fails) > 0), "functional_validity": functional,
               "splits_opened": sorted(_OPENED), "free_disk_GB": round(free, 2)}
    (OUT / f"{pre}_summary{sfx}.txt").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== N2", ds, "===\n", df.to_string(index=False))
    print("FAILURES:", fails, "| noncarrying types:", functional["types_evaded_only_by_noncarrying"])
    print("free", round(free, 2)); tlog(f"{ds} N2 done")


if __name__ == "__main__":
    main()
