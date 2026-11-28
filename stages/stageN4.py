"""Stage N4 driver. modes:
  cheap  : feasibility + original-flow control + random-attacker control, ALL levels, ALL 6 targets,
           means/std over the 5 N2 seeds (hardened_s42 reported separately). No adaptive search.
  probe  : time one constrained DE and one CMA adaptive run (to size the adaptive matrix).
  adaptive <knob> <level> <attacker> [q] [targetscope] : one adaptive sweep cell. targetscope =
           'all6' (default) attacks each target; 's5' only N2_s5.
VALIDATION/TRAIN rows only.  args: ds mode ...
"""
import os, sys, json, time, warnings, shutil
from datetime import datetime
import numpy as np, pandas as pd
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN4_common as K
import impR_relaxed as R
import he_attackers as HE
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
mode = sys.argv[2] if len(sys.argv) > 2 else "cheap"
N_BASE = 1000
c = K.setup(ds); tlog(f"{ds} setup done; rf_acc {c.rf_acc}; targets {list(c.targets)}")

# base = stratified validation attack rows (same sampling family as N3a; n=N_BASE)
meta = c.rsm("fusion_val_attack"); cc = meta["Label"].value_counts(); nm = len(meta); P = []
for lab, cnt in cc.items(): P.append(meta[meta["Label"] == lab].sample(n=min(int(cnt), max(5, round(N_BASE * cnt / nm))), random_state=K.SEED))
ids = set(pd.concat(P)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
labels = km.iloc[order]["Label"].to_numpy()
base = c.rs("fusion_val_attack", c.cols).to_numpy("float64")[keep][order]
tlog(f"base rows {len(base)}")

LEVELS = [("A", x) for x in K.XLEVELS] + [("B", w) for w in K.BWIDTHS]
def lname(knob, lvl): return f"A_X{int(lvl*100)}" if knob == "A" else f"B_{lvl}"

def target_flags(s3, fusion, thr, raw):
    return K.fuse_score_for(c, s3, fusion, raw) > thr

# ---------- shared S1/p2 cache keyed by array id to avoid recompute across targets ----------
def s1p2(raw):
    s1 = c.det.percentile(c.det.kitnet(raw)); p2 = c.s2.predict_proba(raw[:, c.s2i])[:, 1]; return s1, p2
def fuse_from(s3, fusion, raw, s1, p2):
    s3i = [c.I[x] for x in s3.feature_names_in_]
    return c.fuse(fusion, s1, p2, s3.predict_proba(raw[:, s3i])[:, 1])

def agg(vals):
    v = np.array([x for x in vals if x is not None], float)
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)} if len(v) else None

def cheap_report():
    K_RAND = 64
    rng = np.random.default_rng(K.SEED)
    report = {"dataset": ds, "n_base": len(base), "rf_acc": c.rf_acc, "K_random": K_RAND, "levels": {}}
    # real held-out flows pass-share per level (constraint feasibility, model-independent)
    for knob, lvl in LEVELS:
        nm2 = lname(knob, lvl)
        if knob == "A":
            # per-flow bound is defined relative to each flow's OWN value -> real flows trivially pass;
            # feasibility of the bound = share of real flows passing ext+type (bound is self-referential).
            rv = K.ext_valid(c, c.Xte) & K.type_pass(c, c.Xte, c.yte)
            feas_real = round(float(rv.mean()), 4)
        else:
            val = K.make_validator(c, c.yte, "B", lvl)
            feas_real = round(float(val(c.Xte).mean()), 4)
        report["levels"][nm2] = {"knob": knob, "level": str(lvl), "feasibility_real_holdout": feas_real}
    tlog("feasibility done")

    # original-flow control (ii) + random-attacker control (i), per level, per target
    s1b, p2b = s1p2(base)
    for knob, lvl in LEVELS:
        nm2 = lname(knob, lvl); rec = report["levels"][nm2]
        valb = K.make_validator(c, labels, knob, lvl, base=base)
        base_pass = valb(base)
        rec["orig_flow"] = {"n_pass_constraint": int(base_pass.sum()), "frac_pass": round(float(base_pass.mean()), 4), "detection": {}}
        # original-flow detection among passing rows, per target
        det_n2 = []
        for name, (s3, fusion, thr) in c.targets.items():
            if base_pass.sum() == 0: d = None
            else:
                fl = fuse_from(s3, fusion, base[base_pass], s1b[base_pass], p2b[base_pass]) > thr
                d = round(float(fl.mean()), 4)
            if name.startswith("N2_"): det_n2.append(d)
            else: rec["orig_flow"]["detection"]["hardened_s42"] = d
        rec["orig_flow"]["detection"]["N2_seeds_mean_std"] = agg(det_n2)

        # random attacker: sample K candidates/row uniformly in the level's allowed region
        N = len(base); cand = np.repeat(base[:, None, :], K_RAND, axis=1)  # (N,K,77)
        if knob == "A":
            idx, lo, hi = K.build_perflow(c, base, labels, lvl)  # (N,5)
            u = rng.random((N, K_RAND, 5)); sampled = lo[:, None, :] + u * (hi - lo)[:, None, :]
            for j in range(5):
                cand[np.arange(N)[:, None], np.arange(K_RAND)[None, :], idx[:, j][:, None]] = sampled[:, :, j]
        else:
            if lvl == "type_only":
                lo = np.vstack([c.globrange[l][0] for l in labels]); hi = np.vstack([c.globrange[l][1] for l in labels])
            else:
                lo = np.vstack([c.env[lvl][l][0] for l in labels]); hi = np.vstack([c.env[lvl][l][1] for l in labels])
            u = rng.random((N, K_RAND, len(c.DEFI))); sampled = lo[:, None, :] + u * (hi - lo)[:, None, :]
            cand[:, :, c.DEFI] = sampled
        flat = cand.reshape(N * K_RAND, -1)
        labflat = np.repeat(labels, K_RAND)
        valid_flat = K.make_validator(c, labflat, knob, lvl, base=np.repeat(base, K_RAND, axis=0))(flat)
        s1f, p2f = s1p2(flat)
        cand_pass = round(float(valid_flat.mean()), 4)
        rec["random_attacker"] = {"candidates_per_row": K_RAND, "candidate_pass_share": cand_pass, "detection_invalid_as_detected": {}, "valid_evader_found_share": {}}
        dd_n2 = []; vf_n2 = []
        for name, (s3, fusion, thr) in c.targets.items():
            ev_flat = fuse_from(s3, fusion, flat, s1f, p2f) <= thr
            succ = (valid_flat & ev_flat).reshape(N, K_RAND)
            found = succ.any(1); detc = round(float(1.0 - found.mean()), 4); vf = round(float(found.mean()), 4)
            if name.startswith("N2_"): dd_n2.append(detc); vf_n2.append(vf)
            else:
                rec["random_attacker"]["detection_invalid_as_detected"]["hardened_s42"] = detc
                rec["random_attacker"]["valid_evader_found_share"]["hardened_s42"] = vf
        rec["random_attacker"]["detection_invalid_as_detected"]["N2_seeds_mean_std"] = agg(dd_n2)
        rec["random_attacker"]["valid_evader_found_share"]["N2_seeds_mean_std"] = agg(vf_n2)
        tlog(f"cheap level {nm2}: feas_real {rec['feasibility_real_holdout']} candpass {cand_pass} rand_det_mean {agg(dd_n2)['mean'] if agg(dd_n2) else None}")
    return report


def adaptive_cell(knob, lvl, attacker, q, name, builder):
    """One cached adaptive search; returns metric dict (a)+(b)."""
    s3, fusion, thr = c.targets[name]; nm2 = lname(knob, lvl)
    p = c.OUT / f"{c.pre}_adapt_{nm2}_{attacker}_q{q}_{name}.npy"
    pc = c.OUT / f"{c.pre}_adapt_{nm2}_{attacker}_q{q}_{name}_ctr.npz"
    val = K.make_validator(c, labels, knob, lvl, base=base)
    w, st = K.instrumented_wrapper(c, s3, fusion, thr, val)
    if p.exists() and pc.exists():
        fin = np.load(p); z = np.load(pc); st["n_eval"], st["n_valid"], st["n_ve"] = z["ne"], z["nv"], z["nve"]
    else:
        if attacker == "H0": R.QUERIES = q; _, fin = R.search(c.det, w, builder, 3.0, True, f"{nm2}_{name}")
        elif attacker == "H2": fin = HE.de_search(c.det, w, builder, 3.0, f"{nm2}_{name}", q, seed=K.SEED)
        else: fin = HE.cma_search(c.det, w, builder, 3.0, f"{nm2}_{name}", q, seed=K.CMASEED)
        np.save(p, fin); np.savez(pc, ne=st["n_eval"], nv=st["n_valid"], nve=st["n_ve"])
    valid = val(fin); ev = K.fuse_score_for(c, s3, fusion, fin) <= thr; succ = valid & ev
    ne, nv, nve = st["n_eval"], st["n_valid"], st["n_ve"]
    return {"detection_invalid_as_detected": round(float(1 - succ.mean()), 4),
            "valid_evader_found_share": round(float((nve > 0).mean()), 4),
            "valid_candidates_per_row_mean": round(float(nv.mean()), 2),
            "candidate_pass_share": round(float(nv.sum() / ne.sum()), 4) if ne.sum() else None}


if mode == "cheap":
    report = cheap_report()
    report["free_disk_GB"] = round(shutil.disk_usage("C:/").free / 1e9, 2)
    (c.OUT / f"{c.pre}_cheap.txt").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=1, default=str)); tlog("cheap done")

elif mode == "run":
    ALL_LEVELS = [("A", x) for x in K.XLEVELS] + [("B", w) for w in K.BWIDTHS]
    LOOSE3 = [("A", 2.00), ("B", "x4"), ("B", "type_only")]
    builder = K.make_builder(c, base)
    rep = {"dataset": ds, "n_base": len(base), "rf_acc": c.rf_acc,
           "plan": "cheap(all levels x6 targets); adaptive N2_s5 all levels x3 attackers @200q; "
                   "seed-spread H2 x6 targets at 3 loosest levels @200q; 1000q at 2 most-informative levels (s5, x3 attackers)",
           "cheap": cheap_report(), "adaptive": {}}
    tlog("cheap phase done; starting adaptive")
    # (B) N2_s5 all levels x 3 attackers @200q
    for knob, lvl in ALL_LEVELS:
        nm2 = lname(knob, lvl); rep["adaptive"].setdefault(nm2, {})
        for atk in ("H0", "H2", "CMA"):
            rep["adaptive"][nm2][f"s5_{atk}_q200"] = adaptive_cell(knob, lvl, atk, 200, "N2_s5", builder)
        tlog(f"adaptive s5 {nm2} done")
    # (C) seed-spread H2 at 3 loosest levels, all 6 targets
    for knob, lvl in LOOSE3:
        nm2 = lname(knob, lvl); dets = []
        for name in c.targets:
            r = adaptive_cell(knob, lvl, "H2", 200, name, builder)
            rep["adaptive"][nm2][f"{name}_H2_q200"] = r
            if name.startswith("N2_"): dets.append(r["detection_invalid_as_detected"])
        rep["adaptive"][nm2]["H2_q200_N2_seeds_mean_std"] = agg(dets)
        tlog(f"seed-spread {nm2} done")
    # (D) 1000q at the 2 most-informative levels for s5 (lowest s5 H2/CMA detection @200q)
    def s5_mindet(knob, lvl):
        nm2 = lname(knob, lvl); d = rep["adaptive"][nm2]
        return min(d["s5_H2_q200"]["detection_invalid_as_detected"], d["s5_CMA_q200"]["detection_invalid_as_detected"])
    ranked = sorted(ALL_LEVELS, key=lambda kl: s5_mindet(*kl))[:2]
    rep["most_informative_levels_1kq"] = [lname(k, l) for k, l in ranked]
    for knob, lvl in ranked:
        nm2 = lname(knob, lvl)
        for atk in ("H0", "H2", "CMA"):
            rep["adaptive"][nm2][f"s5_{atk}_q1000"] = adaptive_cell(knob, lvl, atk, 1000, "N2_s5", builder)
        tlog(f"1000q {nm2} done")
    # (E) break-point analysis per knob (ordered tight->loose), using s5 strongest-attacker detection
    def strongest_det(nm2):
        d = rep["adaptive"][nm2]
        return min(d["s5_H0_q200"]["detection_invalid_as_detected"], d["s5_H2_q200"]["detection_invalid_as_detected"], d["s5_CMA_q200"]["detection_invalid_as_detected"])
    bp = {}
    for knob, order in (("A", [("A", x) for x in K.XLEVELS]), ("B", [("B", w) for w in K.BWIDTHS])):
        seq = [(lname(k, l), strongest_det(lname(k, l))) for k, l in order]
        b90 = next((n for n, dd in seq if dd < 0.90), None)
        b50 = next((n for n, dd in seq if dd < 0.50), None)
        bp[knob] = {"ordered_detection": seq, "first_below_0.90": b90, "first_below_0.50": b50}
    rep["break_points_s5_strongest"] = bp
    rep["free_disk_GB"] = round(shutil.disk_usage("C:/").free / 1e9, 2)
    (c.OUT / f"{c.pre}_run.txt").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=1, default=str)); tlog("N4 run done")

elif mode == "__never__":
    pass

# ================= PROBE MODE =================
elif mode == "probe":
    s3, fusion, thr = c.targets["N2_s5"]
    val = K.make_validator(c, labels, "B", "x4", base=base)  # a loose-ish level
    b = K.make_builder(c, base)
    for kind in ("H2", "CMA"):
        w, st = K.instrumented_wrapper(c, s3, fusion, thr, val)
        t = time.perf_counter()
        if kind == "H2": fin = HE.de_search(c.det, w, b, 3.0, "probe_H2", 200, seed=K.SEED)
        else: fin = HE.cma_search(c.det, w, b, 3.0, "probe_CMA", 200, seed=K.CMASEED)
        dt = time.perf_counter() - t
        valid = val(fin); ev = K.fuse_score_for(c, s3, fusion, fin) <= thr
        tlog(f"PROBE {kind}: {dt:.0f}s | det(invalid=det) {1 - float((valid&ev).mean()):.4f} | cand_pass {float(st['n_valid'].sum()/st['n_eval'].sum()):.4f}")

# ================= ADAPTIVE MODE =================
elif mode == "adaptive":
    knob = sys.argv[3]; lvl = sys.argv[4]; attacker = sys.argv[5]
    q = int(sys.argv[6]) if len(sys.argv) > 6 else 200
    scope = sys.argv[7] if len(sys.argv) > 7 else "all6"
    lvl_parsed = float(lvl) if knob == "A" else lvl
    nm2 = lname(knob, lvl_parsed)
    names = list(c.targets) if scope == "all6" else ["N2_s5"]
    b = K.make_builder(c, base)
    out = {"dataset": ds, "knob": knob, "level": str(lvl_parsed), "attacker": attacker, "q": q, "targets": {}}
    for name in names:
        s3, fusion, thr = c.targets[name]
        p = c.OUT / f"{c.pre}_adapt_{nm2}_{attacker}_q{q}_{name}.npy"
        val = K.make_validator(c, labels, knob, lvl_parsed, base=base)
        w, st = K.instrumented_wrapper(c, s3, fusion, thr, val)
        if p.exists():
            fin = np.load(p)
        else:
            if attacker == "H0": R.QUERIES = q; _, fin = R.search(c.det, w, b, 3.0, True, f"{nm2}_{name}")
            elif attacker == "H2": fin = HE.de_search(c.det, w, b, 3.0, f"{nm2}_{name}", q, seed=K.SEED)
            else: fin = HE.cma_search(c.det, w, b, 3.0, f"{nm2}_{name}", q, seed=K.CMASEED)
            np.save(p, fin)
        valid = val(fin); ev = K.fuse_score_for(c, s3, fusion, fin) <= thr; succ = valid & ev
        ne = st["n_eval"]; nv = st["n_valid"]; nve = st["n_ve"]
        out["targets"][name] = {
            "detection_invalid_as_detected": round(float(1 - succ.mean()), 4),
            "valid_evader_found_share": round(float((nve > 0).mean()), 4),
            "valid_candidates_per_row_mean": round(float(nv.mean()), 2),
            "candidate_pass_share": round(float(nv.sum() / ne.sum()), 4) if ne.sum() else None}
        tlog(f"{nm2} {attacker} {name}: det {out['targets'][name]['detection_invalid_as_detected']} vfound {out['targets'][name]['valid_evader_found_share']}")
    f = c.OUT / f"{c.pre}_adapt_{nm2}_{attacker}_q{q}_{scope}.txt"
    f.write_text(json.dumps(out, indent=2, default=str)); print(json.dumps(out, indent=1, default=str))
    tlog("adaptive cell done")
