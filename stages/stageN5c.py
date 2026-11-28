"""Stage N5c: ONE pre-registered FROZEN test (only because N5b ran). Criteria C1-C4 as N3d, with E
(envelope-native, JOINT in loop) ADDED to the primary attackers alongside the functionally-constrained
H0/H2/CMA. Secondary non-criterion: consistency-only CMA + E envelope-only. Final models = N5b-retrained
tree+fusion (seed selected on validation only). Test attack rows exclude any used in the N3d sample;
disclose prior reads. Criteria written+SHA256-hashed BEFORE any test read. Read once, no retune.
args: ds mode [seed]   mode = dry (validation, no test read) | run (read test once)
"""
import os, sys, json, time, hashlib, warnings, shutil
from datetime import datetime
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN4_common as K
import stageN5_common as E
import stageN as N
import impV_validity as V
import impR_relaxed as R
import he_attackers as HE
SEED = 42; CMASEED = 123; BUDGET = 3.0
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

ds = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "dry"
ESEED = int(sys.argv[3]) if len(sys.argv) > 3 else 10
DRY = (mode == "dry")
Q = 10 if DRY else 200; N_ATK = 300 if DRY else 3000; FPR_N = 5000 if DRY else 100000
c = K.setup(ds); I = c.I; cols = c.cols
PRE = "impN5c" if ds == "2017" else "c18_n5c"
N5BPRE = "impN5b" if ds == "2017" else "c18_n5b"
s3 = joblib.load(c.OUT / f"{N5BPRE}_s3_seed{ESEED}.joblib"); fb = joblib.load(c.OUT / f"{N5BPRE}_fusion_seed{ESEED}.joblib")
fusion = fb["fusion"]; s3_thr = float(fb["s3_threshold"]); fthr = float(fusion["threshold"])
s3i = [I[x] for x in s3.feature_names_in_]; s2i = c.s2i if ds != "2017" else [I[x] for x in c.s2.feature_names_in_]
joint = E.build_joint(c)
def fscore(raw): return np.asarray(K.fuse_score_for(c, s3, fusion, raw), float)
def fflags(raw): return fscore(raw) > fthr
if ds == "2017":
    import imp_common as CM; SPL = "splits"
    def read_test(n, co): return pd.read_parquet(f"{SPL}/{n}.parquet", columns=co)
    def read_test_meta(n): return pd.read_parquet(f"{SPL}/{n}_meta.parquet")
    PRIOR = "2017 TEST rows read earlier for: earlier design (Step6/7), seed-42 hardened (impF), and N2 seed-5 (N3d). First read for these N5b-retrained models."
else:
    import c18_common as C
    def read_test(n, co): return C.read_split(n, co, allow_test=True)
    def read_test_meta(n): return C.read_split_meta(n, allow_test=True)
    PRIOR = "2018 TEST rows read earlier for: seed-42 hardened (c18_f) and N2 seed-5 (N3d). First read for these N5b-retrained models."

# ---- ExtBuilder (consistency) for the functionally-constrained + consistency-only attackers ----
benign_tr = c.rs("benign_train", cols).to_numpy("float64")
wlo = benign_tr[:, [I[x] for x in (V.WF, V.WB)]].min(0); whi = benign_tr[:, [I[x] for x in (V.WF, V.WB)]].max(0)
if ds == "2017":
    btr = c.rs("benign_train", V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB]).to_numpy("float64")
    Itr = {x: i for i, x in enumerate(V.TCP_FLAGS + [V.WF, V.WB, V.PF, V.PB])}
    tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1); tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
    for k, (w, pp) in enumerate(((V.WF, V.PF), (V.WB, V.PB))):
        sel = tcp_tr & (btr[:, Itr[pp]] > 0); v = btr[sel, Itr[w]]; tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
    benign_lo = np.array([-1., -1.]); benign_hi = tcp_hi.copy()
else:
    tcp_lo, tcp_hi, _p5, benign_lo, benign_hi = c._C.benign_window_ranges(cols, I)
def ext_builder(bb):
    mc, lo_m, span_m, mlo, mhi, seed = c.level1(bb)
    wlr, whr = V.per_row_window_bounds(bb, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    return N.ExtBuilder(bb, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed, win_lo_row=wlr, win_hi_row=whr)

# ---- PRE-REGISTERED CRITERIA (written+hashed BEFORE any test read) ----
CRIT = {"stage": "N5c", "dataset": ds, "final_models": f"N5b-retrained tree+fusion seed {ESEED} (validation-only selection)",
        "primary_attackers": "functionally-constrained H0/H2/CMA-ES(123) (ExtBuilder + type+envelope) AND E envelope-native with JOINT in loop; all @200q, +300% budget",
        "secondary_non_criterion": "consistency-only CMA (ExtBuilder, no functional constraint) and E envelope-only (no joint)",
        "test_sampling": f"attack_test stratified to {N_ATK} rows @seed{SEED}, EXCLUDING rows used in the N3d test sample; benign FPR on first {FPR_N} benign_test rows",
        "CRITERIA": {"C1_worstcase_detection_ge_0.90": "min over primary attackers @200q of fusion detection (invalid-as-detected) >= 0.90",
                     "C2_drop_from_clean_le_0.10": "clean_detection - worstcase_primary <= 0.10",
                     "C3_benign_FPR_le_0.011": "fusion FPR on benign_test <= 0.011",
                     "C4_no_type_below_0.50": "no attack type worst-case primary detection < 0.50 except types with < 50 test rows"},
        "disclosure_prior_test_reads": PRIOR, "commitment": "test read once; no retune after seeing results."}
crit_txt = json.dumps(CRIT, indent=2); crit_hash = hashlib.sha256(crit_txt.encode()).hexdigest()
if not DRY:
    (c.OUT / f"{PRE}_criteria.json").write_text(crit_txt); (c.OUT / f"{PRE}_criteria.sha256").write_text(crit_hash)
print("===== PRE-REGISTERED CRITERIA (" + ds + ") ====="); print(crit_txt); print("SHA-256:", crit_hash); print("=====")
tlog("criteria hashed BEFORE any test read" if not DRY else "DRY: no test read")

# ---- rows: TEST (run) or VALIDATION (dry) ----
if DRY:
    atk_df = c.rs("fusion_val_attack", cols); atk_meta = c.rsm("fusion_val_attack"); ben = c.rs("benign_val", cols).to_numpy("float64")
    excl = set()
else:
    atk_df = read_test("attack_test", cols); atk_meta = read_test_meta("attack_test"); ben = read_test("benign_test", cols).to_numpy("float64")
    # N3d used stratified 3000 @seed42 on attack_test meta -> reconstruct its row_ids to EXCLUDE
    mm = atk_meta.reset_index(drop=True); ccount = mm["Label"].value_counts(); ntot = len(mm); parts = []
    for lab, cnt in ccount.items(): parts.append(mm[mm["Label"] == lab].sample(n=min(int(cnt), max(5, round(3000 * cnt / ntot))), random_state=SEED))
    excl = set(pd.concat(parts)["row_id"])
mm = atk_meta.reset_index(drop=True)
avail = mm[~mm["row_id"].isin(excl)] if excl else mm
cc = avail["Label"].value_counts(); ntot = len(mm); parts = []
for lab, cnt in cc.items():
    parts.append(avail[avail["Label"] == lab].sample(n=min(int(cnt), max(5, round(N_ATK * cnt / ntot))), random_state=SEED))
sel = pd.concat(parts); base = atk_df.to_numpy("float64")[sel.index.to_numpy()]; labels = sel["Label"].to_numpy()
ben_slice = ben[:FPR_N]
tlog(f"{'DRY' if DRY else 'TEST'} base {len(base)} (excluded {len(excl)} N3d rows) | benign {len(ben_slice)}")

clean = float(fflags(base).mean()); fpr = float(fflags(ben_slice).mean())
valF = K.make_validator(c, labels, "B", "1_99", base=base)   # functional: ext+type+envelope
valFj = lambda raw: valF(raw) & joint(raw, labels)

def det_constrained(fin, validate):
    succ = validate(fin) & (fscore(fin) <= fthr); return succ
def run_ext(kind, wrapped, tag):
    p = c.OUT / f"{PRE}_{mode}_{tag}.npy"
    if p.exists(): return np.load(p)
    b = ext_builder(base)
    if kind == "H0": R.QUERIES = Q; _, fin = R.search(c.det, wrapped, b, BUDGET, True, tag)
    elif kind == "H2": fin = HE.de_search(c.det, wrapped, b, BUDGET, tag, Q, seed=SEED)
    else: fin = HE.cma_search(c.det, wrapped, b, BUDGET, tag, Q, seed=CMASEED)
    np.save(p, fin); return fin
wrappedF = lambda raw: np.where(valF(raw), fscore(raw), 1.0)

primary = {}; succ_by = {}
for kind in ("H0", "H2", "CMA"):
    fin = run_ext(kind, wrappedF, f"primF_{kind}"); s = det_constrained(fin, valF)
    primary[f"constrained_{kind}"] = round(float(1 - s.mean()), 4); succ_by[f"constrained_{kind}"] = s
# E + joint (envelope-native)
def run_E(validate, tag):
    p = c.OUT / f"{PRE}_{mode}_{tag}.npy"
    if p.exists(): fin = np.load(p)
    else:
        b = E.make_envbuilder(c, base, labels, "B", "1_99"); fin = E.e_search_fn(c, fscore, b, validate, Q, CMASEED, tag, log=False); np.save(p, fin)
    return fin
finEj = run_E(valFj, "primE_joint"); sEj = det_constrained(finEj, valFj)
primary["E_joint"] = round(float(1 - sEj.mean()), 4); succ_by["E_joint"] = sEj
worst = min(primary.values())
anysucc = np.zeros(len(labels), bool)
for s in succ_by.values(): anysucc |= s
# secondary (non-criterion)
finCons = run_ext("CMA", lambda raw: fscore(raw), "secCons_CMA"); sec_cons = round(float(fflags(finCons).mean()), 4)
finEenv = run_E(valF, "secE_env"); sEenv = det_constrained(finEenv, valF); sec_Eenv = round(float(1 - sEenv.mean()), 4)
# per-type worst-case (primary)
pertype = {}
for t in sorted(set(labels)):
    m = labels == t; n = int(m.sum()); pertype[str(t)] = {"n": n, "worstcase_detection": round(1 - float(anysucc[m].mean()), 4) if n else None}
bad = [t for t, v in pertype.items() if v["n"] >= 50 and v["worstcase_detection"] is not None and v["worstcase_detection"] < 0.50]
res = {"C1_worstcase_detection_ge_0.90": {"value": round(worst, 4), "by_attacker": primary, "pass": bool(worst >= 0.90)},
       "C2_drop_from_clean_le_0.10": {"clean": round(clean, 4), "worst": round(worst, 4), "drop": round(clean - worst, 4), "pass": bool(clean - worst <= 0.10)},
       "C3_benign_FPR_le_0.011": {"value": round(fpr, 4), "pass": bool(fpr <= 0.011)},
       "C4_no_type_below_0.50": {"offending_ge50": bad, "pass": bool(len(bad) == 0)}}
fails = [k for k, v in res.items() if not v["pass"]]
report = {"dataset": ds, "mode": mode, "criteria_sha256": crit_hash, "final_model_seed": ESEED,
          "clean_detection": round(clean, 4), "benign_fpr": round(fpr, 4), "primary": res,
          "secondary_noncriterion": {"consistency_only_CMA": sec_cons, "E_envelope_only": sec_Eenv},
          "per_type_worstcase_primary": pertype, "ALL_PASS": bool(len(fails) == 0), "FAILED": fails,
          "disclosure": PRIOR, "free_disk_GB": round(shutil.disk_usage("C:/").free / 1e9, 2)}
(c.OUT / f"{PRE}_result_{mode}.txt").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=1, default=str)); tlog(f"N5c {mode} done; failed={fails}")
