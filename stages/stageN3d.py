"""Stage N3d: ONE pre-registered FROZEN test, once per dataset. Criteria file written + SHA-256 hashed
BEFORE any test row is read (text+hash printed). Final selected models = N2 retrained tree+fusion
seed 5 (selected on validation only). PRIMARY criteria judged on the FUNCTIONALLY-CONSTRAINED attacker
(ExtBuilder + RF type-classifier + per-type envelope; H0, H2, CMA-ES seed 123) @200q. SECONDARY,
non-criterion: the unconstrained N2 consistent attacker (H0, H2) on the same test rows.
args: ds mode   mode = dry (use VALIDATION splits, read NO test) | run (read test once)
"""
import os, sys, json, time, hashlib, warnings, shutil
from datetime import datetime
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN as N
import impV_validity as V
import impR_relaxed as R
import he_attackers as HE
SEED = 42; CMASEED = 123; ESEED = 5
BUDGET = 3.0
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
mode = sys.argv[2] if len(sys.argv) > 2 else "dry"
DRY = (mode == "dry")
Q = 10 if DRY else 200; N_ATK = 300 if DRY else 3000; FPR_N = 5000 if DRY else 100000

# ---------------- dataset setup ----------------
if ds == "2017":
    import imp_common as CM; from imp_common import OUT_DIR
    import impS_regression as S, impD_adversarial_loop as D
    OUT = OUT_DIR; pre = "impN3d"; SPLITS = "splits"
    cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    rs, rsm = CM.read_split, CM.read_split_meta
    det = R.Detectors(cols, I)
    s2 = joblib.load(OUT / "impD_round2_s2.joblib")
    s3 = joblib.load(OUT / f"impN2_s3_seed{ESEED}.joblib")
    blob = joblib.load(OUT / f"impN2_fusion_seed{ESEED}.joblib"); fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = D.fused_score
    s2i = [I[c] for c in s2.feature_names_in_]; s3i = [I[c] for c in s3.feature_names_in_]
    level1 = lambda bb: S.level1_seed(bb, cols, I)
    def read_test(name, columns):  # 2017 guard has no allow_test -> read parquet directly (authorised for N3d)
        return pd.read_parquet(f"{SPLITS}/{name}.parquet", columns=columns)
    def read_test_meta(name):
        return pd.read_parquet(f"{SPLITS}/{name}_meta.parquet")
    MODELS_SEEN_BEFORE = "2017 TEST rows were read in earlier stages for: the earlier design models (Step6/7) and the seed-42 hardened models (impF)."
else:
    import c18_common as C, c18_c2 as C2
    OUT = C.OUT_DIR; pre = "c18_n3d"
    cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    rs, rsm = C.read_split, C.read_split_meta
    det = C.C18Detectors(cols, I)
    s2 = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2; det.s2i = [I[c] for c in s2.feature_names_in_]
    s3 = joblib.load(OUT / f"c18_n2_s3_seed{ESEED}.joblib")
    blob = joblib.load(OUT / f"c18_n2_fusion_seed{ESEED}.joblib"); fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = C2.fused_score
    s2i = det.s2i; s3i = [I[c] for c in s3.feature_names_in_]
    level1 = lambda bb: (lambda t: (list(t[0]),) + tuple(t[1:]))(C2.level1_seed_2018(bb, I))
    def read_test(name, columns): return C.read_split(name, columns, allow_test=True)
    def read_test_meta(name): return C.read_split_meta(name, allow_test=True)
    MODELS_SEEN_BEFORE = "2018 TEST rows were read in an earlier stage for: the seed-42 hardened models (c18_f)."

fus_thr = float(fusion["threshold"])
def fuse_score(raw):
    s1 = det.percentile(det.kitnet(raw))
    return fuse(fusion, s1, s2.predict_proba(raw[:, s2i])[:, 1], s3.predict_proba(raw[:, s3i])[:, 1])
def fuse_flags(raw): return fuse_score(raw) > fus_thr

# ---------------- proxies from TRAIN attack flows only (no test) ----------------
att = rs("timing_train_attack", cols).to_numpy("float64")
att_lab = rsm("timing_train_attack")["Label"].to_numpy()
_fa = np.where(np.isfinite(att), att, np.nan); cmin = np.nanmin(_fa, 0); cmax = np.nanmax(_fa, 0)
def san(M): return np.clip(np.nan_to_num(np.array(M, float), nan=0.0, posinf=1e300, neginf=-1e300), cmin, cmax)
att_s = san(att)
Xtr, Xte, ytr, yte = train_test_split(att_s, att_lab, test_size=0.3, random_state=SEED, stratify=att_lab)
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED, class_weight="balanced_subsample").fit(Xtr, ytr)
classes = list(rf.classes_); cls_idx = {c: i for i, c in enumerate(classes)}
rf_acc = round(float(accuracy_score(yte, rf.predict(Xte))), 4)
DEF = ['Flow Bytes/s', 'Flow Packets/s', 'Fwd Packets/s', 'Bwd Packets/s', 'Total Length of Fwd Packets',
       'Fwd Packet Length Mean', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Subflow Fwd Bytes',
       'Avg Fwd Segment Size', 'act_data_pkt_fwd', 'Flow Duration', 'FIN Flag Count', 'SYN Flag Count',
       'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWE Flag Count',
       'ECE Flag Count', 'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
       'Total Fwd Packets', 'Total Backward Packets', 'Subflow Fwd Packets', 'Subflow Bwd Packets',
       'Init_Win_bytes_forward', 'Init_Win_bytes_backward']
DEF = [c for c in DEF if c in I]; DEFI = [I[c] for c in DEF]
env_lo, env_hi = {}, {}
for t in set(att_lab):
    r = att_s[att_lab == t][:, DEFI]; env_lo[t] = np.percentile(r, 1, axis=0); env_hi[t] = np.percentile(r, 99, axis=0)
def envelope_pass(raw, labels):
    rsn = san(raw)[:, DEFI]
    lo = np.vstack([env_lo.get(l, np.full(len(DEFI), -np.inf)) for l in labels])
    hi = np.vstack([env_hi.get(l, np.full(len(DEFI), np.inf)) for l in labels])
    tol = 1e-6 * np.maximum(np.abs(lo), np.abs(hi)) + 1e-6
    return ((rsn >= lo - tol) & (rsn <= hi + tol)).all(1)
def type_pass(raw, labels):
    proba = rf.predict_proba(san(raw)); out = np.zeros(len(labels), bool)
    for k, l in enumerate(labels):
        j = cls_idx.get(l); out[k] = (proba[k, j] >= 0.5) if j is not None else False
    return out
def func_pass(raw, labels): return envelope_pass(raw, labels) & type_pass(raw, labels)
tlog(f"proxies ready; rf_acc {rf_acc}")

# ---------------- PRE-REGISTERED CRITERIA (written+hashed BEFORE any test read) ----------------
CRIT = {
 "stage": "N3d", "dataset": ds, "final_models": f"N2 retrained hardened tree+fusion, seed {ESEED} (selected on validation only)",
 "model_selection_rule": "Among N2 seeds 5-9 (near-identical validation clean/FPR), seed 5 pre-committed: validation clean fusion ~0.953(2017)/0.999(2018), FPR<=1%, N3a constrained detection 1.000@200q. Selection used validation only.",
 "attacker_budget": "+300% (budget=3.0), 200 queries", "cma_seed": CMASEED,
 "primary_attacker": "functionally-constrained: ExtBuilder (extended validity) + RF type-classifier (P(orig type)>=0.5) + per-type 1-99pct envelope; H0 hillclimb, H2 DE(seed42), CMA-ES(seed123)",
 "test_sampling": f"attack_test stratified-sampled to {N_ATK} rows at seed {SEED}; benign FPR on first {FPR_N} benign_test rows",
 "CRITERIA": {
   "C1_worstcase_detection_ge_0.90": "min over {H0,H2,CMA-ES} @200q of constrained detection of the fusion >= 0.90",
   "C2_drop_from_clean_le_0.10": "clean_detection - worstcase_constrained_detection <= 0.10",
   "C3_benign_FPR_le_0.011": "fusion FPR on benign_test <= 0.011",
   "C4_no_type_below_0.50": "no attack type has worst-case constrained detection < 0.50, except types with < 50 test rows"},
 "secondary_non_criterion": "unconstrained N2 consistent attacker (H0,H2) detection on the same test rows (to show whether 2017 breaks without the functional constraint)",
 "disclosure_prior_test_reads": MODELS_SEEN_BEFORE + " This is the FIRST test read for these N2 retrained seed-5 models.",
 "commitment": "test rows read once; no re-run or retune after seeing the result."}
crit_txt = json.dumps(CRIT, indent=2)
crit_hash = hashlib.sha256(crit_txt.encode()).hexdigest()
if not DRY:
    (OUT / f"{pre}_criteria.json").write_text(crit_txt)
    (OUT / f"{pre}_criteria.sha256").write_text(crit_hash)
print("================ PRE-REGISTERED CRITERIA (" + ds + ") ================")
print(crit_txt)
print("CRITERIA SHA-256:", crit_hash)
print("=====================================================================")
tlog("criteria written+hashed BEFORE any test read" if not DRY else "DRY: criteria shown, no test read")

# ---------------- read the evaluation rows (TEST in run mode; VALIDATION in dry mode) ----------------
if DRY:
    atk_name, ben_name = "fusion_val_attack", "benign_val"
    atk_df = rs(atk_name, cols); atk_meta = rsm(atk_name); ben = rs(ben_name, cols).to_numpy("float64")
else:
    atk_name, ben_name = "attack_test", "benign_test"
    atk_df = read_test(atk_name, cols); atk_meta = read_test_meta(atk_name); ben = read_test(ben_name, cols).to_numpy("float64")
tlog(f"{'DRY(val)' if DRY else 'TEST'} read: attack rows {len(atk_df)} benign rows {len(ben)}")

# stratified attack sample (pre-registered seed)
mm = atk_meta.reset_index(drop=True); ccount = mm["Label"].value_counts(); ntot = len(mm); parts = []
for lab, cnt in ccount.items():
    parts.append(mm[mm["Label"] == lab].sample(n=min(int(cnt), max(5, round(N_ATK * cnt / ntot))), random_state=SEED))
sel_idx = pd.concat(parts).index.to_numpy()
base = atk_df.to_numpy("float64")[sel_idx]; labels = mm.loc[sel_idx, "Label"].to_numpy()
ben_slice = ben[:FPR_N]
tlog(f"attack base {len(base)} | benign FPR rows {len(ben_slice)}")

# ---------------- builder + attackers ----------------
WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
benign_tr = rs("benign_train", cols).to_numpy("float64")
wlo = benign_tr[:, [I[c] for c in (WF, WB)]].min(0); whi = benign_tr[:, [I[c] for c in (WF, WB)]].max(0)
if ds == "2017":
    btr = rs("benign_train", V.TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
    Itr = {c: i for i, c in enumerate(V.TCP_FLAGS + [WF, WB, PF, PB])}
    tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1); tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
    for k, (w, pp) in enumerate(((WF, PF), (WB, PB))):
        sel = tcp_tr & (btr[:, Itr[pp]] > 0); v = btr[sel, Itr[w]]; tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
    benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()
else:
    tcp_lo, tcp_hi, _p5, benign_lo, benign_hi = C.benign_window_ranges(cols, I)
def make_builder(bb):
    mc, lo_m, span_m, mlo, mhi, seed = level1(bb)
    wlr, whr = V.per_row_window_bounds(bb, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    return N.ExtBuilder(bb, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed, win_lo_row=wlr, win_hi_row=whr)
def wrapped(labs):
    def w(raw):
        s = np.asarray(fuse_score(raw), float).copy(); s[~func_pass(raw, labs)] = 1.0; return s
    return w
def attack(scorer, kind, qq, tag):
    p = OUT / f"{pre}_{tag}.npy"
    if p.exists(): return np.load(p)
    b = make_builder(base)
    if kind == "H0": R.QUERIES = qq; _, fin = R.search(det, scorer, b, BUDGET, True, tag)
    elif kind == "H2": fin = HE.de_search(det, scorer, b, BUDGET, tag, qq, seed=SEED)
    else: fin = HE.cma_search(det, scorer, b, BUDGET, tag, qq, seed=CMASEED)
    np.save(p, fin); return fin

# ---------------- clean + FPR ----------------
clean_det = float(fuse_flags(base).mean()); fpr = float(fuse_flags(ben_slice).mean())
tlog(f"clean_det {clean_det:.4f} fpr {fpr:.4f}")

# ---------------- PRIMARY: constrained attacker ----------------
def constrained_detect(fin, labs):
    valid = func_pass(fin, labs); evades = fuse_score(fin) <= fus_thr; succ = valid & evades
    return 1.0 - float(succ.mean()), succ
wc = wrapped(labels); con = {}; succ_by = {}
for kind in ("H0", "H2", "CMA"):
    fin = attack(wc, kind, Q, f"con_{kind}_q{Q}"); d, succ = constrained_detect(fin, labels)
    con[kind] = round(d, 4); succ_by[kind] = succ; tlog(f"constrained {kind}: detection {d:.4f}")
worst_con = min(con.values())
# any-attacker success per row (attacker picks best of the three) for worst-case per-type detection
any_succ = np.zeros(len(labels), bool)
for s in succ_by.values(): any_succ |= s
pertype = {}
for t in sorted(set(labels)):
    m = labels == t; n = int(m.sum())
    pertype[str(t)] = {"n": n, "worstcase_detection": round(1.0 - float(any_succ[m].mean()), 4) if n else None}

# ---------------- SECONDARY: unconstrained N2 attacker (non-criterion) ----------------
def plain(raw): return np.asarray(fuse_score(raw), float)
unc = {}
for kind in ("H0", "H2"):
    fin = attack(plain, kind, Q, f"unc_{kind}_q{Q}")
    unc[kind] = round(float(fuse_flags(fin).mean()), 4); tlog(f"unconstrained {kind}: detection {unc[kind]}")

# ---------------- evaluate criteria ----------------
drop = clean_det - worst_con
bad_types = [t for t, v in pertype.items() if v["n"] >= 50 and v["worstcase_detection"] is not None and v["worstcase_detection"] < 0.50]
results = {
 "C1_worstcase_detection_ge_0.90": {"value": round(worst_con, 4), "by_attacker": con, "pass": bool(worst_con >= 0.90)},
 "C2_drop_from_clean_le_0.10": {"clean": round(clean_det, 4), "worstcase": round(worst_con, 4), "drop": round(drop, 4), "pass": bool(drop <= 0.10)},
 "C3_benign_FPR_le_0.011": {"value": round(fpr, 4), "pass": bool(fpr <= 0.011)},
 "C4_no_type_below_0.50": {"offending_types_ge50rows": bad_types, "pass": bool(len(bad_types) == 0)}}
failures = [k for k, v in results.items() if not v["pass"]]
report = {"dataset": ds, "mode": mode, "criteria_sha256": crit_hash, "final_model_seed": ESEED,
          "rf_type_acc": rf_acc, "clean_detection": round(clean_det, 4), "benign_fpr": round(fpr, 4),
          "primary_constrained": results, "per_type_worstcase_constrained": pertype,
          "secondary_unconstrained_noncriterion": unc,
          "ALL_CRITERIA_PASS": bool(len(failures) == 0), "FAILED_CRITERIA": failures,
          "disclosure": CRIT["disclosure_prior_test_reads"], "free_disk_GB": round(shutil.disk_usage("C:/").free / 1e9, 2)}
(OUT / f"{pre}_result_{mode}.txt").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=1, default=str))
tlog(f"N3d {mode} done; failures={failures}")
