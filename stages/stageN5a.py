"""Stage N5a: envelope-native attacker E vs the N4 adaptive attacker and random sampler.
modes: probe (time one E cell) | run (reduced plan: E s5 all 7 levels @200q + 1000q at 2 informative;
E seed-spread all 6 targets at envelope 1-99 and type_only @200q + 1000q at 1-99; functional check;
save s5 1-99 evaders for the packet check). Gate: E detection < 0.90 at envelope 1-99 on either ds.
VALIDATION/TRAIN rows only.  args: ds mode"""
import os, sys, json, time, warnings, shutil
from datetime import datetime
import numpy as np, pandas as pd
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN4_common as K
import stageN5_common as E
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
mode = sys.argv[2] if len(sys.argv) > 2 else "run"
N_BASE = 1000
N5PRE = "impN5" if ds == "2017" else "c18_n5"   # explicit prefix (c.pre.replace was case-sensitive -> 'impN4' unchanged)
c = K.setup(ds); tlog(f"{ds} setup; rf_acc {c.rf_acc}")
meta = c.rsm("fusion_val_attack"); cc = meta["Label"].value_counts(); nm = len(meta); P = []
for lab, cnt in cc.items(): P.append(meta[meta["Label"] == lab].sample(n=min(int(cnt), max(5, round(N_BASE * cnt / nm))), random_state=K.SEED))
ids = set(pd.concat(P)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
labels = km.iloc[order]["Label"].to_numpy()
base = c.rs("fusion_val_attack", c.cols).to_numpy("float64")[keep][order]
tlog(f"base {len(base)}")

LEVELS = [("B", "1_99"), ("B", "x2"), ("B", "x4"), ("B", "type_only"), ("A", 0.50), ("A", 1.00), ("A", 2.00)]
def lname(knob, lvl): return f"A_X{int(lvl*100)}" if knob == "A" else f"B_{lvl}"
TLFI = c.I['Total Length of Fwd Packets']

def run_E(knob, lvl, name, budget):
    s3, fusion, thr = c.targets[name]; nm2 = lname(knob, lvl)
    p = c.OUT / f"{N5PRE}_E_{nm2}_{name}_q{budget}.npy"
    val = K.make_validator(c, labels, knob, lvl, base=base)
    if p.exists():
        fin = np.load(p)
    else:
        b = E.make_envbuilder(c, base, labels, knob, lvl)
        fin = E.e_search(c, s3, fusion, thr, b, val, budget, K.CMASEED, f"E_{nm2}_{name}_q{budget}", log=(budget >= 1000))
        np.save(p, fin)
    valid = val(fin); evades = K.fuse_score_for(c, s3, fusion, fin) <= thr; succ = valid & evades
    return fin, {"detection_invalid_as_detected": round(float(1 - succ.mean()), 4),
                 "valid_evader_found_share": round(float(succ.mean()), 4),
                 "valid_share": round(float(valid.mean()), 4)}, succ

def agg(vals):
    v = np.array([x for x in vals if x is not None], float)
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)} if len(v) else None

if mode == "probe":
    t = time.perf_counter()
    fin, m, _ = run_E("B", "1_99", "N2_s5", 200)
    tlog(f"PROBE E B_1_99 s5 @200q: {time.perf_counter()-t:.0f}s | detection {m['detection_invalid_as_detected']} valid_found {m['valid_evader_found_share']} valid_share {m['valid_share']}")
    sys.exit(0)

# ---------------- RUN: reduced plan (GATE-CRITICAL FIRST) ----------------
# load N4 comparison (adaptive s5 + random mean) for side-by-side
n4 = json.load(open(c.OUT / f"{c.pre}_run.txt"))
report = {"dataset": ds, "n_base": len(base), "rf_acc": c.rf_acc,
          "attacker": "E (envelope-native CMA in u-space, 50 random valid seeds)",
          "reductions": ["n_base=1000 (stratified val attack)",
                         "GATE-CRITICAL levels 1-99 + type_only run on ALL 6 targets @200q FIRST",
                         "other 5 levels (x2,x4,A_X50/100/200) run on N2_s5 only @200q",
                         "1000q only at envelope 1-99 (all targets) + the single most-informative other level (s5)",
                         "full 7-level x 5-seed x 1000q cross-product NOT run (time)"],
          "levels": {}}
def ensure(nm2): report["levels"].setdefault(nm2, {})
def attach_n4(nm2):
    a = n4["adaptive"].get(nm2, {}); ch = n4["cheap"]["levels"].get(nm2, {})
    report["levels"][nm2]["N4_adaptive_s5_strongest"] = round(min(a.get("s5_H0_q200", {}).get("detection_invalid_as_detected", 1),
        a.get("s5_H2_q200", {}).get("detection_invalid_as_detected", 1), a.get("s5_CMA_q200", {}).get("detection_invalid_as_detected", 1)), 4) if a else None
    report["levels"][nm2]["N4_random_N2_mean"] = ch.get("random_attacker", {}).get("detection_invalid_as_detected", {}).get("N2_seeds_mean_std", {}).get("mean") if ch else None

# (1) GATE-CRITICAL: seed-spread all 6 targets at envelope 1-99 and type_only @200q
for knob, lvl in [("B", "1_99"), ("B", "type_only")]:
    nm2 = lname(knob, lvl); ensure(nm2); dets = []; founds = []
    for name in c.targets:
        fin, m, succ = run_E(knob, lvl, name, 200)
        report["levels"][nm2][f"E_{name}_q200"] = m
        if name == "N2_s5": report["levels"][nm2]["E_s5_q200"] = m
        if name.startswith("N2_"): dets.append(m["detection_invalid_as_detected"]); founds.append(m["valid_evader_found_share"])
    report["levels"][nm2]["E_N2_seeds_detection_mean_std"] = agg(dets)
    report["levels"][nm2]["E_N2_seeds_valid_found_mean_std"] = agg(founds)
    attach_n4(nm2)
    tlog(f"GATE seed-spread {nm2}: E N2 det {agg(dets)}")
# decide + save gate immediately (robust to later interruption)
e199 = report["levels"]["B_1_99"]["E_N2_seeds_detection_mean_std"]
report["GATE_E_detect_at_1_99_below_0.90"] = bool(e199["mean"] < 0.90) if e199 else None
(c.OUT / f"{N5PRE}a_gate.txt").write_text(json.dumps({"ds": ds, "gate": report["GATE_E_detect_at_1_99_below_0.90"], "E_1_99_N2": e199, "E_type_only_N2": report["levels"]["B_type_only"]["E_N2_seeds_detection_mean_std"]}, indent=2))
tlog(f"GATE decided: E@1-99 N2 mean {e199['mean'] if e199 else None} -> run_N5b={report['GATE_E_detect_at_1_99_below_0.90']}")

# (2) other 5 levels on N2_s5 @200q (sweep/comparison)
for knob, lvl in [("B", "x2"), ("B", "x4"), ("A", 0.50), ("A", 1.00), ("A", 2.00)]:
    nm2 = lname(knob, lvl); ensure(nm2)
    fin, m, succ = run_E(knob, lvl, "N2_s5", 200)
    report["levels"][nm2]["E_s5_q200"] = m; attach_n4(nm2)
    tlog(f"E s5 {nm2} @200q: det {m['detection_invalid_as_detected']} found {m['valid_evader_found_share']}")

# (3) 1000q: envelope 1-99 (all 6 targets) + single most-informative other level for s5
dets1k = []
for name in c.targets:
    _, m, _ = run_E("B", "1_99", name, 1000)
    report["levels"]["B_1_99"][f"E_{name}_q1000"] = m
    if name.startswith("N2_"): dets1k.append(m["detection_invalid_as_detected"])
report["levels"]["B_1_99"]["E_N2_seeds_detection_q1000_mean_std"] = agg(dets1k)
info = sorted([kl for kl in LEVELS if lname(*kl) != "B_1_99"], key=lambda kl: report["levels"][lname(*kl)]["E_s5_q200"]["detection_invalid_as_detected"])[:1]
report["most_informative_1kq"] = ["B_1_99"] + [lname(*kl) for kl in info]
for knob, lvl in info:
    _, m, _ = run_E(knob, lvl, "N2_s5", 1000); report["levels"][lname(knob, lvl)]["E_s5_q1000"] = m
tlog("1000q done")

# (4) functional check on E's seed-5 envelope-1-99 evaders
fin5, m5, succ5 = run_E("B", "1_99", "N2_s5", 200)
ev = fin5[succ5]; evlab = labels[succ5]
func = {"n_evaders": int(len(ev))}
if len(ev):
    proba = c.rf.predict_proba(c.san(ev))
    tp = np.array([proba[k, c.cls_idx[l]] if l in c.cls_idx else 0.0 for k, l in enumerate(evlab)])
    zfp = (ev[:, TLFI] <= 0)
    func["type_prob_mean"] = round(float(tp.mean()), 4); func["type_prob_ge0.5_share"] = round(float((tp >= 0.5).mean()), 4)
    func["zero_fwd_payload_share"] = round(float(zfp.mean()), 4)
    func["by_type"] = {}
    for t in sorted(set(evlab)):
        mm = evlab == t; func["by_type"][str(t)] = {"n": int(mm.sum()), "zero_fwd_payload": round(float(zfp[mm].mean()), 4),
                                                     "type_prob_mean": round(float(tp[mm].mean()), 4)}
    np.save(c.OUT / f"{N5PRE}_E_evaders_B_1_99_s5.npy", ev)
    np.save(c.OUT / f"{N5PRE}_E_evaders_B_1_99_s5_labels.npy", evlab.astype(object))
report["functional_check_s5_B_1_99"] = func

# GATE
e199 = report["levels"]["B_1_99"]["E_N2_seeds_detection_mean_std"]
report["GATE_E_detect_at_1_99_below_0.90"] = bool(e199["mean"] < 0.90) if e199 else None
report["free_disk_GB"] = round(shutil.disk_usage("C:/").free / 1e9, 2)
(c.OUT / f"{N5PRE}a_run.txt").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=1, default=str)); tlog(f"N5a done; gate(<0.90 @1-99)={report['GATE_E_detect_at_1_99_below_0.90']}")
