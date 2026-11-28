"""R part 2: re-run the FINAL N5b model (selected seed per dataset) under consistency-only CMA-ES, E
(envelope 1-99), and E+joint at 200 queries, on up to CAP validation attack flows per type (all types).
Report per-type detection with bootstrap 95% CIs and whether it agrees with the earlier N5b numbers.
Intended to run against the RELEASE code (PYTHONPATH -> nids-robustness-release/src). args: ds"""
import os, sys, json, warnings
from datetime import datetime
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN4_common as K
import stageN5_common as E
import stageN as N
import impV_validity as V
import he_attackers as HE
SEED = 42; CMASEED = 123; Q = 200; CAP = int(os.environ.get("R2_CAP", 400)); NBOOT = 1000
def tlog(m): print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)
ds = sys.argv[1]
c = K.setup(ds); I = c.I; cols = c.cols
SEL = 11 if ds == "2017" else 10
PP = "impR2" if ds == "2017" else "c18_r2"; N5BPRE = "impN5b" if ds == "2017" else "c18_n5b"
s2i = c.s2i if ds != "2017" else [I[x] for x in c.s2.feature_names_in_]
if ds == "2017":
    import imp_common as CM; import impD_adversarial_loop as Dm; fused = Dm.fused_score; rsm = CM.read_split_meta; rs = CM.read_split
else:
    import c18_common as C, c18_c2 as C2; fused = C2.fused_score; rsm = C.read_split_meta; rs = C.read_split
s3 = joblib.load(c.OUT / f"{N5BPRE}_s3_seed{SEL}.joblib"); fb = joblib.load(c.OUT / f"{N5BPRE}_fusion_seed{SEL}.joblib")
fusion = fb["fusion"]; fthr = float(fusion["threshold"]); s3iF = [I[x] for x in s3.feature_names_in_]
def fscore(raw):
    s1 = c.det.percentile(c.det.kitnet(raw)); return np.asarray(fused(fusion, s1, c.s2.predict_proba(raw[:, s2i])[:, 1], s3.predict_proba(raw[:, s3iF])[:, 1]), float)
joint = E.build_joint(c, ref_max=500)

# ---- up to CAP validation attack flows per type (all types) ----
meta = rsm("fusion_val_attack"); parts = []
for lab, g in meta.groupby("Label"):
    parts.append(g.sample(n=min(len(g), CAP), random_state=SEED))
sub = pd.concat(parts); keep = meta["row_id"].isin(set(sub["row_id"])).to_numpy()
km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
labels = km.iloc[order]["Label"].to_numpy()
base = rs("fusion_val_attack", cols).to_numpy("float64")[keep][order]
tlog(f"{ds} base {len(base)} over {len(set(labels))} types (CAP {CAP}/type)")
valE = K.make_validator(c, labels, "B", "1_99", base=base); valEj = lambda raw: valE(raw) & joint(raw, labels)

# builders
_bw = rs("benign_train", [V.WF, V.WB]).to_numpy("float64"); wlo = _bw.min(0); whi = _bw.max(0)
if ds == "2017":
    btr = rs("benign_train", V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB]).to_numpy("float64")
    Itr = {x: i for i, x in enumerate(V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB])}
    tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1); tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
    for k, (w, pp) in enumerate(((V.WF, V.PF), (V.WB, V.PB))):
        selm = tcp_tr & (btr[:, Itr[pp]] > 0); vv = btr[selm, Itr[w]]; tcp_lo[k] = vv.min(); tcp_hi[k] = vv.max()
    benign_lo = np.array([-1., -1.]); benign_hi = tcp_hi.copy()
else:
    tcp_lo, tcp_hi, _p5, benign_lo, benign_hi = c._C.benign_window_ranges(cols, I)
def ext_builder(bb):
    mc, lo_m, span_m, mlo, mhi, sd = c.level1(bb); wlr, whr = V.per_row_window_bounds(bb, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    return N.ExtBuilder(bb, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, sd, win_lo_row=wlr, win_hi_row=whr)

def run(attacker):
    p = c.OUT / f"{PP}_{attacker}.npy"
    if p.exists(): return np.load(p)
    if attacker == "consistency_CMA":
        b = ext_builder(base); fin = HE.cma_search(c.det, fscore, b, 3.0, f"{PP}_cons", Q, seed=CMASEED, log=False)
    elif attacker == "E_env":
        b = E.make_envbuilder(c, base, labels, "B", "1_99"); fin = E.e_search_fn(c, fscore, b, valE, Q, CMASEED, f"{PP}_Eenv", log=False)
    else:
        b = E.make_envbuilder(c, base, labels, "B", "1_99"); fin = E.e_search_fn(c, fscore, b, valEj, Q, CMASEED, f"{PP}_Ejoint", log=False)
    np.save(p, fin); return fin

def detflags(attacker, fin):
    if attacker == "consistency_CMA": return fscore(fin) > fthr
    val = valE if attacker == "E_env" else valEj
    succ = val(fin) & (fscore(fin) <= fthr); return ~succ  # detected = not (valid & evades)

def boot_ci(flags, seed=0):
    if len(flags) == 0: return (None, None)
    rng = np.random.default_rng(seed); f = flags.astype(float); n = len(f)
    ms = np.array([f[rng.integers(n, size=n)].mean() for _ in range(NBOOT)])
    return round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)

# earlier N5b numbers (selected seed) for agreement
try:
    n5b = json.load(open(c.OUT / f"{N5BPRE}_eval_s{SEL}.txt"))["attackers"]
    earlier = {"consistency_CMA": n5b.get("consistency_CMA_q200"), "E_env": n5b.get("E_env_1_99_q200"), "E_joint": n5b.get("E_joint_1_99_q200")}
except Exception:
    earlier = {}

report = {"dataset": ds, "selected_seed": SEL, "cap_per_type": CAP, "n_base": int(len(base)),
          "note": f"Re-run of final N5b model (seed {SEL}) with the release-equivalent code; up to {CAP}/type (reduced from 1500 for the 11pm budget).",
          "attackers": {}, "agreement_vs_N5b_eval": {}}
for attacker in ("consistency_CMA", "E_env", "E_joint"):
    fin = run(attacker); flags = detflags(attacker, fin)
    overall = round(float(flags.mean()), 4); lo, hi = boot_ci(flags)
    per_type = {}
    for t in sorted(set(labels)):
        m = labels == t; fl = flags[m]; cl, ch = boot_ci(fl, seed=hash(t) % 1000)
        per_type[str(t)] = {"n": int(m.sum()), "detection": round(float(fl.mean()), 4), "ci95": [cl, ch]}
    report["attackers"][attacker] = {"overall_detection": overall, "overall_ci95": [lo, hi], "per_type": per_type}
    e = earlier.get(attacker)
    report["agreement_vs_N5b_eval"][attacker] = {"R2_overall": overall, "N5b_eval": e,
        "agree_within_ci": (bool(lo <= e <= hi) if (e is not None and lo is not None) else None), "abs_diff": (round(abs(overall - e), 4) if e is not None else None)}
    tlog(f"{attacker}: overall {overall} ci {lo,hi} | N5b_eval {e}")
(c.OUT / f"{PP}_report.json").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps({k: {"overall": v["overall_detection"], "ci": v["overall_ci95"]} for k, v in report["attackers"].items()}, indent=1))
tlog("R2 done")
