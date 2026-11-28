"""Stage N3a: functional-validity constraint. Build two proxies from REAL attack flows (train split
only): (1) RF type classifier (predict attack type; evasion passes if P(orig type)>=0.5), (2) per-type
behavioural envelope (1st-99th pctile of defining features). Put BOTH in the attacker loop (scorer
wrapper: functionally-invalid candidate -> detected=1.0). Attack = N2 retrained fusion (seed 5).
Report, per dataset: share of OLD N2 consistent evaders passing each proxy; detection of the N2
fusion under the functionally-constrained attacker (H0,H2 @200q and @1000q); #attack types that
cannot be evaded at all under the constraint. VALIDATION/TRAIN rows only.  args: ds [mode]
"""
import os, sys, json, time, warnings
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
SEED = 42
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:8.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
mode = sys.argv[2] if len(sys.argv) > 2 else "run"
smoke = (mode == "smoke")
q, n3 = (6, 300) if smoke else (200, 3000)
q1k = 30 if smoke else 1000
sub_n = 80 if smoke else 400
ESEED = 5  # attack the N2 retrained seed-5 fusion (the round-trip model)

# ---------------- dataset setup (mirror stageN2/stageN_attack) ----------------
if ds == "2017":
    import imp_common as CM; from imp_common import OUT_DIR, read_split, read_split_meta
    import impS_regression as S, impD_adversarial_loop as D
    OUT = OUT_DIR; pre = "impN3a"
    cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = R.Detectors(cols, I)
    s2 = joblib.load(OUT / "impD_round2_s2.joblib")
    s3 = joblib.load(OUT / f"impN2_s3_seed{ESEED}.joblib")
    blob = joblib.load(OUT / f"impN2_fusion_seed{ESEED}.joblib"); fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = D.fused_score
    s2i = [I[c] for c in s2.feature_names_in_]; s3i = [I[c] for c in s3.feature_names_in_]
    level1 = lambda bb: S.level1_seed(bb, cols, I)
    OLD = {"H0": OUT / f"impN2_s{ESEED}_fusion_H0_q200.npy", "H2": OUT / f"impN2_s{ESEED}_fusion_H2_q200.npy"}
else:
    import c18_common as C, c18_c2 as C2; from c18_common import read_split, read_split_meta
    OUT = C.OUT_DIR; pre = "c18_n3a"
    cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = C.C18Detectors(cols, I)
    s2 = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2; det.s2i = [I[c] for c in s2.feature_names_in_]
    s3 = joblib.load(OUT / f"c18_n2_s3_seed{ESEED}.joblib")
    blob = joblib.load(OUT / f"c18_n2_fusion_seed{ESEED}.joblib"); fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = C2.fused_score
    s2i = det.s2i; s3i = [I[c] for c in s3.feature_names_in_]
    level1 = lambda bb: (lambda t: (list(t[0]),) + tuple(t[1:]))(C2.level1_seed_2018(bb, I))
    OLD = {"H0": OUT / f"c18_n2_s{ESEED}_fusion_H0_q200.npy", "H2": OUT / f"c18_n2_s{ESEED}_fusion_H2_q200.npy"}

fus_thr = float(fusion["threshold"])
def fuse_score(raw):
    s1 = det.percentile(det.kitnet(raw))
    return fuse(fusion, s1, s2.predict_proba(raw[:, s2i])[:, 1], s3.predict_proba(raw[:, s3i])[:, 1])

# ---------------- real attack flows (train) + sanitation range ----------------
att = read_split("timing_train_attack", cols).to_numpy("float64")
att_lab = read_split_meta("timing_train_attack")["Label"].to_numpy()
_fa = np.where(np.isfinite(att), att, np.nan); cmin = np.nanmin(_fa, 0); cmax = np.nanmax(_fa, 0)
def san(M): return np.clip(np.nan_to_num(np.array(M, float), nan=0.0, posinf=1e300, neginf=-1e300), cmin, cmax)
att_s = san(att)

# ---------------- proxy 1: RF type classifier ----------------
Xtr, Xte, ytr, yte = train_test_split(att_s, att_lab, test_size=0.3, random_state=SEED, stratify=att_lab)
rf = RandomForestClassifier(n_estimators=(40 if smoke else 200), n_jobs=-1, random_state=SEED, class_weight="balanced_subsample")
rf.fit(Xtr, ytr)
yp = rf.predict(Xte)
classes = list(rf.classes_); cls_idx = {c: i for i, c in enumerate(classes)}
per_type_acc = {}
for t in sorted(set(yte)):
    m = yte == t; per_type_acc[str(t)] = {"n_test": int(m.sum()), "acc": round(float(accuracy_score(yte[m], yp[m])), 4)}
overall_acc = round(float(accuracy_score(yte, yp)), 4)
tlog(f"RF type clf overall acc {overall_acc}")

# ---------------- proxy 2: per-type behavioural envelope ----------------
DEF_RATES = ['Flow Bytes/s', 'Flow Packets/s', 'Fwd Packets/s', 'Bwd Packets/s']
DEF_FWDPAY = ['Total Length of Fwd Packets', 'Fwd Packet Length Mean', 'Fwd Packet Length Max',
              'Fwd Packet Length Min', 'Subflow Fwd Bytes', 'Avg Fwd Segment Size', 'act_data_pkt_fwd']
DEF_DUR = ['Flow Duration']
DEF_FLAGS = ['FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
             'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count', 'Fwd PSH Flags', 'Bwd PSH Flags',
             'Fwd URG Flags', 'Bwd URG Flags']
DEF_COUNTS = ['Total Fwd Packets', 'Total Backward Packets', 'Subflow Fwd Packets', 'Subflow Bwd Packets']
DEF_WINS = ['Init_Win_bytes_forward', 'Init_Win_bytes_backward']
DEFINING = [c for c in (DEF_RATES + DEF_FWDPAY + DEF_DUR + DEF_FLAGS + DEF_COUNTS + DEF_WINS) if c in I]
DEFI = [I[c] for c in DEFINING]
env_lo, env_hi = {}, {}
for t in set(att_lab):
    rows = att_s[att_lab == t][:, DEFI]
    env_lo[t] = np.percentile(rows, 1, axis=0); env_hi[t] = np.percentile(rows, 99, axis=0)
tlog(f"envelopes built for {len(env_lo)} types on {len(DEFINING)} defining features")

# ---------------- reference: do REAL held-out flows pass the proxies? (calibration control) ----------------
def _env_pass_raw(Xs, labs):
    rs = Xs[:, DEFI]
    lo = np.vstack([env_lo[l] for l in labs]); hi = np.vstack([env_hi[l] for l in labs])
    tol = 1e-6 * np.maximum(np.abs(lo), np.abs(hi)) + 1e-6
    return ((rs >= lo - tol) & (rs <= hi + tol)).all(1)
_ep = _env_pass_raw(Xte, yte)
_tp_proba = rf.predict_proba(Xte)
_tp = np.array([_tp_proba[k, cls_idx[l]] >= 0.5 for k, l in enumerate(yte)])
ref_real = {"n": int(len(yte)), "env_pass": round(float(_ep.mean()), 4), "type_pass": round(float(_tp.mean()), 4),
            "pass_both": round(float((_ep & _tp).mean()), 4),
            "per_type_env_pass": {str(t): round(float(_ep[yte == t].mean()), 4) for t in sorted(set(yte))}}
tlog(f"REAL held-out proxy calibration: env {ref_real['env_pass']} type {ref_real['type_pass']} both {ref_real['pass_both']}")

# ---------------- proxy pass tests (row-aligned to `labels`) ----------------
def envelope_pass(raw, labels):
    rs = san(raw)[:, DEFI]
    lo = np.vstack([env_lo.get(l, np.full(len(DEFI), -np.inf)) for l in labels])
    hi = np.vstack([env_hi.get(l, np.full(len(DEFI), np.inf)) for l in labels])
    tol = 1e-6 * np.maximum(np.abs(lo), np.abs(hi)) + 1e-6
    return ((rs >= lo - tol) & (rs <= hi + tol)).all(1)
def type_pass(raw, labels):
    proba = rf.predict_proba(san(raw))
    out = np.zeros(len(labels), bool)
    for k, l in enumerate(labels):
        j = cls_idx.get(l, None)
        out[k] = (proba[k, j] >= 0.5) if j is not None else False
    return out
def func_pass(raw, labels):
    return envelope_pass(raw, labels) & type_pass(raw, labels)

# ---------------- eval base + labels (same stratified sampling as N2) ----------------
meta = read_split_meta("fusion_val_attack"); cc = meta["Label"].value_counts(); nm = len(meta); P = []
for lab, c_ in cc.items(): P.append(meta[meta["Label"] == lab].sample(n=min(int(c_), max(5, round(n3 * c_ / nm))), random_state=SEED))
ids = set(pd.concat(P)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
labels = km.iloc[order]["Label"].to_numpy()
base = read_split("fusion_val_attack", cols).to_numpy("float64")[keep][order]
if smoke: base = base[:n3]; labels = labels[:n3]
tlog(f"{ds} base rows {len(base)}")

# ---------------- share of OLD N2 consistent evaders passing each proxy ----------------
old_share = {}
for atk, p in OLD.items():
    if not os.path.exists(p): old_share[atk] = {"error": "missing"}; continue
    a = np.load(p); lb = labels[:len(a)] if len(a) <= len(labels) else labels
    a = a[:len(lb)]
    evmask = fuse_score(a) <= fus_thr  # evaded the N2 fusion
    ev = a[evmask]; evlab = lb[evmask]
    if len(ev) == 0: old_share[atk] = {"n_evaders": 0}; continue
    tp = type_pass(ev, evlab); ep = envelope_pass(ev, evlab)
    old_share[atk] = {"n_evaders": int(len(ev)), "pass_type_clf": round(float(tp.mean()), 4),
                      "pass_envelope": round(float(ep.mean()), 4), "pass_both": round(float((tp & ep).mean()), 4)}
tlog(f"old-evader proxy shares: {old_share}")

# ---------------- builder (ExtBuilder, same as N2) ----------------
WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
benign = read_split("benign_train", cols).to_numpy("float64")
wlo = benign[:, [I[c] for c in (WF, WB)]].min(0); whi = benign[:, [I[c] for c in (WF, WB)]].max(0)
if ds == "2017":
    btr = read_split("benign_train", V.TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
    Itr = {c: i for i, c in enumerate(V.TCP_FLAGS + [WF, WB, PF, PB])}
    tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1)
    tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
    for k, (w, pp) in enumerate(((WF, PF), (WB, PB))):
        sel = tcp_tr & (btr[:, Itr[pp]] > 0); v = btr[sel, Itr[w]]; tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
    benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()
else:
    tcp_lo, tcp_hi, _p5, benign_lo, benign_hi = C.benign_window_ranges(cols, I)

def make_builder(bb):
    mc, lo_m, span_m, mlo, mhi, seed = level1(bb)
    wlr, whr = V.per_row_window_bounds(bb, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    return N.ExtBuilder(bb, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed, win_lo_row=wlr, win_hi_row=whr)

def wrapped_scorer(labs):
    def w(raw):
        s = np.asarray(fuse_score(raw), float)
        ok = func_pass(raw, labs)
        s = s.copy(); s[~ok] = 1.0
        return s
    return w

def run_attack(atk, rows, labs, qq, tag):
    p = OUT / f"{pre}_{tag}.npy"
    if p.exists(): return np.load(p)
    b = make_builder(rows); sc = wrapped_scorer(labs)
    if atk == "H0":
        R.QUERIES = qq; _, fin = R.search(det, sc, b, 3.0, True, tag)
    else:
        fin = HE.de_search(det, sc, b, 3.0, tag, qq, seed=SEED)
    np.save(p, fin); return fin

def constrained_metrics(fin, labs):
    valid = func_pass(fin, labs); evades = fuse_score(fin) <= fus_thr
    succ = valid & evades  # functionally-valid AND evades the fusion
    detection = 1.0 - float(succ.mean())
    # types that cannot be evaded at all under the constraint
    cannot = []
    for t in sorted(set(labs)):
        m = labs == t
        if m.sum() and not succ[m].any(): cannot.append(str(t))
    return {"detection_under_constraint": round(detection, 4), "frac_valid": round(float(valid.mean()), 4),
            "frac_valid_and_evades": round(float(succ.mean()), 4), "n_rows": int(len(labs)),
            "types_cannot_evade": cannot, "n_types_cannot_evade": len(cannot),
            "n_types_total": int(len(set(labs)))}

report = {"dataset": ds, "mode": mode, "attack_target": f"N2_retrained_fusion_seed{ESEED}",
          "rf_type_clf": {"overall_acc": overall_acc, "per_type": per_type_acc},
          "real_holdout_proxy_calibration": ref_real,
          "defining_features": DEFINING, "old_evader_proxy_share": old_share, "constrained_attack": {}}

sub = base[:sub_n]; sublab = labels[:sub_n]
for atk in ("H0", "H2"):
    fin = run_attack(atk, base, labels, q, f"{atk}_q{q}"); tlog(f"{atk} @{q}q done")
    rec = {"q200": constrained_metrics(fin, labels)}
    fin1k = run_attack(atk, sub, sublab, q1k, f"{atk}_q{q1k}_sub"); tlog(f"{atk} @{q1k}q done")
    rec["q1000_sub"] = constrained_metrics(fin1k, sublab)
    report["constrained_attack"][atk] = rec
    tlog(f"{atk}: det200 {rec['q200']['detection_under_constraint']} det1k {rec['q1000_sub']['detection_under_constraint']}")

import shutil
report["free_disk_GB"] = round(shutil.disk_usage("C:/").free / 1e9, 2)
(OUT / f"{pre}_summary.txt").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=1, default=str))
tlog("N3a done")
