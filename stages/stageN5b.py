"""Stage N5b: retrain against E. Harvest E's evaders on TRAIN rows vs design-seed tree+fusion (42,1-4),
2 rounds x 6000 rows, accumulate, retrain tree+fusion per eval seed 10-14. Branch (per the <30% joint
rule): JOINT check inside E's loop for harvest AND eval; report detection under E (envelope-only) and
E+joint, plus consistency-only CMA, N4-adaptive CMA, and the random sampler. Levels 1-99 + type-only,
200+1000q. Clean, FPR, drop-from-clean (fail if >0.10). Modes parallelise + checkpoint every cell.
args: ds mode [arg]   modes: harvest <dseed> | retrain | eval <eseed> | report
"""
import os, sys, json, time, hashlib, warnings, shutil
from datetime import datetime
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN4_common as K
import stageN5_common as E
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

ds = sys.argv[1]; mode = sys.argv[2]
NEED_RT = (mode == "retrain"); NEED_BV = (mode in ("retrain", "eval"))  # lazy heavy loads (harvest stays lean)
DESIGN = [42, 1, 2, 3, 4]; EVAL = [10, 11, 12, 13, 14]
HARV_N = int(os.environ.get("N5B_HARVN", 6000)); Q = int(os.environ.get("N5B_Q", 200))
CMASEED = K.CMASEED; ASEED = 42; JOINT = True  # <30% branch
c = K.setup(ds)
I = c.I; cols = c.cols
PRE = "impN5b" if ds == "2017" else "c18_n5b"
joint_pass = E.build_joint(c)

# ---- N2-style retrain machinery (ported) ----
if ds == "2017":
    import imp_common as CM; import impS_regression as S, impD_adversarial_loop as Dm
    OUT = CM.OUT_DIR
    s2cols = list(c.s2.feature_names_in_); s3cols = list(joblib.load(OUT / "impF_s3.joblib").feature_names_in_)
    s2i = [I[x] for x in s2cols]; s3i = [I[x] for x in s3cols]
    if NEED_BV:
        bval = CM.read_split("benign_val", cols).to_numpy("float64"); half = min(len(bval) // 2, 100000)
        bslice = bval[half:2 * half] if len(bval) >= 2 * half else bval[half:]
    if NEED_RT:
        A2full = pd.read_parquet(OUT / "impF_A2.parquet"); aug0 = A2full.iloc[:80000].reset_index(drop=True); A2_extra = A2full.iloc[80000:].reset_index(drop=True)
        att_df = CM.read_split("timing_train_attack", cols)
        blob = joblib.load(OUT / "impD_tuning.joblib"); tuning0 = blob["tuning"]; s1_benign_full = blob["s1_benign"]; base_tun = tuning0["original"]["feat"]
        benign_entry = {"feat": bval[:half], "s1": s1_benign_full[:half]}
    design_s3 = lambda s: joblib.load(OUT / f"impH2_s3_seed{s}.joblib"); design_fus = lambda s: joblib.load(OUT / f"impH2_fusion_seed{s}.joblib")
    def make_fusion(name, s3o):
        def s3s(raw): return s3o.predict_proba(raw[:, s3i])[:, 1]
        import impR_relaxed as R
        R.QUERIES = Q
        # reuse N2's tune cache if present else compute (ExtBuilder-style tune via relaxed search)
        pt = OUT / f"{PRE}_{name}_tune.npy"
        if pt.exists(): fin_ts3 = np.load(pt)
        else:
            from stageN import ExtBuilder as _EB  # relaxed tune (consistency) builder
            b = _build_rule(base_tun); _, fin_ts3 = R.search(c.det, s3s, b, 3.0, False, f"tune_{name}"); np.save(pt, fin_ts3)
        tuning = dict(tuning0); tuning["relaxed_vs_s3"] = {"feat": fin_ts3, "s1": c.det.percentile(c.det.kitnet(fin_ts3))}
        fusion = Dm.fit_fusion(c.s2, s3o, s2i, s3i, benign_entry, tuning)
        s3_thr = float(np.quantile(s3o.predict_proba(bval[:half, s3i])[:, 1], 0.99, method="higher"))
        return fusion, s3_thr
    def train_tree(seed, a3_extra):
        bdf = CM.read_split("benign_train", cols).sample(n=50000, random_state=seed)
        Dm.RANDOM_STATE = seed; Dm.SEED = seed
        _s2, s3 = Dm.train_trees(aug0, a3_extra, bdf, bdf, att_df, att_df, s2cols, s3cols); return s3
    fused = Dm.fused_score; level1 = c.level1
else:
    import c18_common as C, c18_c2 as C2
    OUT = C.OUT_DIR
    s2cols = list(c.s2.feature_names_in_); s3cols = list(joblib.load(OUT / "c18_f_s3.joblib").feature_names_in_)
    s2i = [I[x] for x in s2cols]; s3i = [I[x] for x in s3cols]
    BEN_FPR = 50000
    if NEED_BV:
        bval = C.read_split("benign_val", cols).to_numpy("float64")
        thr_b = bval[:BEN_FPR]; bslice = bval[BEN_FPR:2 * BEN_FPR] if len(bval) >= 2 * BEN_FPR else bval[BEN_FPR:]
    if NEED_RT:
        A2 = pd.read_parquet(OUT / "c18_f_A2.parquet")
        att_df = C.read_split("timing_train_attack", cols)
        benign_entry = {"feat": thr_b, "s1": c.det.percentile(c.det.kitnet(thr_b))}
        C2.SEED = 42; base_tun, _ = C2.build_sample_2018(cols)
        rel_s2 = np.load(OUT / "c18_f_tune_relaxed_vs_s2.npy"); rel_kit = np.load(OUT / "c18_f_tune_relaxed_vs_kitnet.npy")
    design_s3 = lambda s: joblib.load(OUT / f"c18_h2_s3_seed{s}.joblib"); design_fus = lambda s: joblib.load(OUT / f"c18_h2_fusion_seed{s}.joblib")
    def _lvl1flows():
        b = _build_rule(base_tun); return b.build(b.init_D(), budget=0.0)
    def make_fusion(name, s3o):
        import impR_relaxed as R; R.QUERIES = Q
        pt = OUT / f"{PRE}_{name}_tune.npy"
        def s3s(raw): return s3o.predict_proba(raw[:, s3i])[:, 1]
        if pt.exists(): fin_ts3 = np.load(pt)
        else:
            b = _build_rule(base_tun); _, fin_ts3 = R.search(c.det, s3s, b, 3.0, False, f"tune_{name}"); np.save(pt, fin_ts3)
        tuning = {"original": {"feat": base_tun, "s1": c.det.percentile(c.det.kitnet(base_tun))},
                  "level1": {"feat": _lvl1flows(), "s1": c.det.percentile(c.det.kitnet(_lvl1flows()))},
                  "relaxed_vs_s2": {"feat": rel_s2, "s1": c.det.percentile(c.det.kitnet(rel_s2))},
                  "relaxed_vs_kitnet": {"feat": rel_kit, "s1": c.det.percentile(c.det.kitnet(rel_kit))},
                  "relaxed_vs_s3": {"feat": fin_ts3, "s1": c.det.percentile(c.det.kitnet(fin_ts3))}}
        fusion = C2.fit_fusion_logistic(c.s2, s3o, s2i, s3i, benign_entry, tuning)
        s3_thr = C2.threshold_for(s3o.predict_proba(thr_b[:, s3i])[:, 1]); return fusion, s3_thr
    def train_tree(seed, a3frame):
        bdf = C.read_split("benign_train", cols).sample(n=50000, random_state=seed); C2.SEED = seed
        _s2, s3 = C2.train_trees(a3frame, bdf, att_df, s2cols, s3cols); return s3
    fused = C2.fused_score; level1 = c.level1

import impV_validity as V
def _build_rule(bb):  # consistency-only ExtBuilder (for fusion tuning + consistency-only attacker)
    import stageN as N
    labels = np.array([""] * len(bb))
    if ds == "2017":
        btr = CM.read_split("benign_train", V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB]).to_numpy("float64")
        Itr = {x: i for i, x in enumerate(V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB])}
        tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1); tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
        for k, (w, pp) in enumerate(((V.WF, V.PF), (V.WB, V.PB))):
            sel = tcp_tr & (btr[:, Itr[pp]] > 0); v = btr[sel, Itr[w]]; tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
        benign_lo = np.array([-1., -1.]); benign_hi = tcp_hi.copy()
    else:
        tcp_lo, tcp_hi, _p5, benign_lo, benign_hi = c._C.benign_window_ranges(cols, I)
    benign = c.rs("benign_train", cols).to_numpy("float64")
    wlo = benign[:, [I[x] for x in (V.WF, V.WB)]].min(0); whi = benign[:, [I[x] for x in (V.WF, V.WB)]].max(0)
    mc, lo_m, span_m, mlo, mhi, seed = level1(bb)
    wlr, whr = V.per_row_window_bounds(bb, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    return N.ExtBuilder(bb, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed, win_lo_row=wlr, win_hi_row=whr)

# ---- train attack rows (features + labels) for harvest ----
if mode == "harvest":
    tr_lab = c.rsm("timing_train_attack")["Label"].to_numpy()
    tr_X = c.rs("timing_train_attack", cols).to_numpy("float64")

def e_harvest(score_fn, rows, labs, validate, tag):
    b = E.make_envbuilder(c, rows, labs, "B", "1_99")
    fin = E.e_search_fn(c, score_fn, b, validate, Q, CMASEED, tag, log=False)
    return fin

def validator_for(labs, joint):
    base_val = K.make_validator(c, labs, "B", "1_99", base=None)
    if not joint: return base_val
    def v(raw): return base_val(raw) & joint_pass(raw, labs)
    return v

# ================= HARVEST (one design seed) =================
if mode == "harvest":
    d = int(sys.argv[3]); s3d = design_s3(d); fb = design_fus(d); fusd = fb["fusion"]; thrd = float(fb["s3_threshold"])
    rng = np.random.default_rng(1000 + d)
    allev = []
    for rnd in (1, 2):
        p = OUT / f"{PRE}_harv_d{d}_r{rnd}.npy"
        if p.exists(): allev.append(np.load(p)); tlog(f"d{d} r{rnd} cached {len(allev[-1])}"); continue
        idx = rng.choice(len(tr_X), size=min(HARV_N, len(tr_X)), replace=False)
        rows = tr_X[idx]; labs = tr_lab[idx]; val = validator_for(labs, JOINT)
        ev_rows = []
        for tgt, sfn, thr in (("fusion", lambda raw: K.fuse_score_for(c, s3d, fusd, raw), fusd["threshold"]),
                              ("tree", lambda raw: s3d.predict_proba(c.san(raw)[:, s3i])[:, 1], thrd)):
            fin = e_harvest(sfn, rows, labs, val, f"harv_d{d}_r{rnd}_{tgt}")
            succ = val(fin) & (np.asarray(sfn(fin)) <= thr)
            ev_rows.append(fin[succ]); tlog(f"d{d} r{rnd} {tgt}: {int(succ.sum())}/{len(fin)} joint-valid evaders")
        ev = np.vstack(ev_rows) if ev_rows else np.zeros((0, len(cols)))
        np.save(p, ev); allev.append(ev)
    tot = np.vstack(allev) if allev else np.zeros((0, len(cols)))
    tlog(f"design seed {d} harvest total evaders: {len(tot)}")

# ================= RETRAIN =================
elif mode == "retrain":
    evs = []
    for d in DESIGN:
        for rnd in (1, 2):
            p = OUT / f"{PRE}_harv_d{d}_r{rnd}.npy"
            if p.exists():
                e = np.load(p)
                if len(e): evs.append(pd.DataFrame(e, columns=cols))
    new_ev = pd.concat(evs, ignore_index=True).drop_duplicates() if evs else pd.DataFrame(columns=cols)
    tlog(f"E-harvested evaders for aug: {len(new_ev)}")
    if ds == "2017":
        extra = pd.concat([A2_extra, new_ev], ignore_index=True)
        A_full = pd.concat([aug0, extra], ignore_index=True)
    else:
        A_full = pd.concat([A2, new_ev], ignore_index=True)
    ap = OUT / f"{PRE}_AE.parquet"; A_full.to_parquet(ap, index=False)
    hashes = {ap.name: sha(ap)}
    for s in EVAL:
        tp = OUT / f"{PRE}_s3_seed{s}.joblib"; fp = OUT / f"{PRE}_fusion_seed{s}.joblib"
        if tp.exists() and fp.exists(): tlog(f"seed {s} cached")
        else:
            s3s = train_tree(s, (extra if ds == "2017" else A_full))
            fusion, s3_thr = make_fusion(f"s{s}", s3s)
            joblib.dump(s3s, tp); joblib.dump({"fusion": fusion, "s3_threshold": s3_thr, "seed": s}, fp)
            tlog(f"retrained seed {s}")
        hashes[tp.name] = sha(tp); hashes[fp.name] = sha(fp)
    (OUT / f"{PRE}_hashes.txt").write_text(json.dumps(hashes, indent=2)); tlog("hashes saved (pre-eval)")
    print(json.dumps({"n_evaders": len(new_ev), "hashes": hashes}, indent=1))

# ================= EVAL (one eval seed) =================
elif mode == "eval":
    s = int(sys.argv[3]); s3s = joblib.load(OUT / f"{PRE}_s3_seed{s}.joblib"); fb = joblib.load(OUT / f"{PRE}_fusion_seed{s}.joblib")
    fusion = fb["fusion"]; s3_thr = float(fb["s3_threshold"]); fthr = float(fusion["threshold"])
    # eval base = 1000 val attack rows
    meta = c.rsm("fusion_val_attack"); cc = meta["Label"].value_counts(); nm = len(meta); P = []
    for lab, cnt in cc.items(): P.append(meta[meta["Label"] == lab].sample(n=min(int(cnt), max(5, round(1000 * cnt / nm))), random_state=ASEED))
    ids = set(pd.concat(P)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
    km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    labels = km.iloc[order]["Label"].to_numpy(); base = c.rs("fusion_val_attack", cols).to_numpy("float64")[keep][order]
    def fflags(raw):
        s1 = c.det.percentile(c.det.kitnet(raw)); return fused(fusion, s1, c.s2.predict_proba(raw[:, s2i])[:, 1], s3s.predict_proba(raw[:, s3i])[:, 1]) > fthr
    def fscore(raw):
        s1 = c.det.percentile(c.det.kitnet(raw)); return fused(fusion, s1, c.s2.predict_proba(raw[:, s2i])[:, 1], s3s.predict_proba(raw[:, s3i])[:, 1])
    rec = {"seed": s, "clean": round(float(fflags(base).mean()), 4),
           "FPR": round(float(fflags(bslice).mean()), 4), "attackers": {}}
    valE = K.make_validator(c, labels, "B", "1_99", base=base)
    valEj = lambda raw: valE(raw) & joint_pass(raw, labels)
    valTO = K.make_validator(c, labels, "B", "type_only", base=base)
    valTOj = lambda raw: valTO(raw) & joint_pass(raw, labels)
    def E_det(validate, level, qq, tag):
        p = OUT / f"{PRE}_eval_s{s}_{tag}.npy"
        if p.exists(): fin = np.load(p)
        else:
            b = E.make_envbuilder(c, base, labels, "B", level); fin = E.e_search_fn(c, fscore, b, validate, qq, CMASEED, tag, log=False); np.save(p, fin)
        succ = validate(fin) & (np.asarray(fscore(fin)) <= fthr); return round(float(1 - succ.mean()), 4)
    import he_attackers as HE, impR_relaxed as R
    # E envelope-only + E+joint, 1-99 and type_only, 200 + 1000q
    for level, vv, vvj in (("1_99", valE, valEj), ("type_only", valTO, valTOj)):
        for qq in (200, 1000):
            rec["attackers"][f"E_env_{level}_q{qq}"] = E_det(vv, level, qq, f"Eenv_{level}_q{qq}")
            rec["attackers"][f"E_joint_{level}_q{qq}"] = E_det(vvj, level, qq, f"Ejoint_{level}_q{qq}")
    # consistency-only CMA (ExtBuilder, no functional constraint) @1-99 200q
    def cma_consistency():
        p = OUT / f"{PRE}_eval_s{s}_consCMA.npy"
        if p.exists(): fin = np.load(p)
        else:
            b = _build_rule(base); fin = HE.cma_search(c.det, fscore, b, 3.0, f"consCMA_s{s}", 200, seed=CMASEED, log=False); np.save(p, fin)
        return round(float(fflags(fin).mean()), 4)
    rec["attackers"]["consistency_CMA_q200"] = cma_consistency()
    # N4 adaptive = ExtBuilder + functional-constraint wrapped scorer, CMA @1-99 200q
    def n4_adaptive():
        p = OUT / f"{PRE}_eval_s{s}_n4adaptCMA.npy"
        if p.exists(): fin = np.load(p)
        else:
            b = _build_rule(base); wrapped = lambda raw: np.where(valE(raw), np.asarray(fscore(raw)), 1.0)
            fin = HE.cma_search(c.det, wrapped, b, 3.0, f"n4adapt_s{s}", 200, seed=CMASEED, log=False); np.save(p, fin)
        succ = valE(fin) & (np.asarray(fscore(fin)) <= fthr); return round(float(1 - succ.mean()), 4)
    rec["attackers"]["N4_adaptive_q200"] = n4_adaptive()
    # random sampler in-envelope (best of 64)
    rng = np.random.default_rng(ASEED); Kr = 64; defI = np.array(c.DEFI)
    lo = np.vstack([c.env["1_99"][l][0] for l in labels]); hi = np.vstack([c.env["1_99"][l][1] for l in labels])
    cand = np.repeat(base[:, None, :], Kr, 1); u = rng.random((len(base), Kr, len(defI))); cand[:, :, defI] = lo[:, None, :] + u * (hi - lo)[:, None, :]
    flat = cand.reshape(-1, len(cols)); labf = np.repeat(labels, Kr)
    okf = K.make_validator(c, labf, "B", "1_99", base=np.repeat(base, Kr, 0))(flat); evf = np.asarray(fscore(flat)) <= fthr
    found = (okf & evf).reshape(len(base), Kr).any(1); rec["attackers"]["random_q64"] = round(float(1 - found.mean()), 4)
    # drops from clean (fail if >0.10) for the primary (E+joint) + E envelope
    rec["drop_from_clean"] = {k: round(rec["clean"] - v, 4) for k, v in rec["attackers"].items()}
    rec["FAIL_joint_primary"] = bool(max(rec["clean"] - rec["attackers"][f"E_joint_1_99_q{qq}"] for qq in (200, 1000)) > 0.10)
    (OUT / f"{PRE}_eval_s{s}.txt").write_text(json.dumps(rec, indent=2)); print(json.dumps(rec, indent=1)); tlog(f"eval seed {s} done")

# ================= REPORT =================
elif mode == "report":
    recs = [json.load(open(OUT / f"{PRE}_eval_s{s}.txt")) for s in EVAL if os.path.exists(OUT / f"{PRE}_eval_s{s}.txt")]
    def agg(key, sub=None):
        vals = [(r["attackers"][sub] if sub else r[key]) for r in recs]
        v = np.array(vals, float); return {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
    out = {"dataset": ds, "branch": "joint-in-loop (<30% joint-pass)", "eval_seeds": EVAL, "n_seeds": len(recs),
           "clean": agg("clean"), "FPR": agg("FPR"), "attackers": {}}
    if recs:
        for k in recs[0]["attackers"]:
            out["attackers"][k] = agg(None, k); out["attackers"][k]["drop_from_clean"] = round(out["clean"]["mean"] - out["attackers"][k]["mean"], 4)
            out["attackers"][k]["FAIL_drop>0.10"] = bool(out["attackers"][k]["drop_from_clean"] > 0.10)
    (OUT / f"{PRE}_report.txt").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1)); tlog("N5b report done")
