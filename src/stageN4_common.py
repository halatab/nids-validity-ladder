"""Stage N4 shared machinery: dataset setup, targets (N2 seeds 5-9 + earlier hardened), RF type
classifier + per-type top-5 defining features (one-vs-rest importances) + per-type envelopes at
multiple widths, the constraint LEVELS for Knob A (per-flow invariant bound) and Knob B (envelope
width), an instrumented scorer-wrapper (per-row counters for valid / valid&evasive candidates), and
cheap controls (feasibility, original-flow, random attacker). VALIDATION/TRAIN rows only."""
import os, sys, warnings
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
from step6_checks import any_violation

SEED = 42; CMASEED = 123
N2_SEEDS = [5, 6, 7, 8, 9]
XLEVELS = [0.10, 0.25, 0.50, 1.00, 2.00]
BWIDTHS = ["1_99", "0.1_99.9", "x2", "x4", "type_only"]
DEF = ['Flow Bytes/s', 'Flow Packets/s', 'Fwd Packets/s', 'Bwd Packets/s', 'Total Length of Fwd Packets',
       'Fwd Packet Length Mean', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Subflow Fwd Bytes',
       'Avg Fwd Segment Size', 'act_data_pkt_fwd', 'Flow Duration', 'FIN Flag Count', 'SYN Flag Count',
       'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWE Flag Count',
       'ECE Flag Count', 'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
       'Total Fwd Packets', 'Total Backward Packets', 'Subflow Fwd Packets', 'Subflow Bwd Packets',
       'Init_Win_bytes_forward', 'Init_Win_bytes_backward']


class Ctx:
    pass


def setup(ds):
    c = Ctx(); c.ds = ds
    if ds == "2017":
        import imp_common as CM; from imp_common import OUT_DIR
        import impS_regression as S, impD_adversarial_loop as Dm
        c.OUT = OUT_DIR; c.pre = "impN4"
        c.cols = CM.feature_columns(); c.I = {col: i for i, col in enumerate(c.cols)}
        c.rs, c.rsm = CM.read_split, CM.read_split_meta
        c.det = R.Detectors(c.cols, c.I)
        c.s2 = joblib.load(OUT_DIR / "impD_round2_s2.joblib")
        c.fuse = Dm.fused_score
        c.s2i = [c.I[x] for x in c.s2.feature_names_in_]
        c.level1 = lambda bb: S.level1_seed(bb, c.cols, c.I)
        c.targets = {}
        for s in N2_SEEDS:
            s3 = joblib.load(OUT_DIR / f"impN2_s3_seed{s}.joblib"); bl = joblib.load(OUT_DIR / f"impN2_fusion_seed{s}.joblib")
            c.targets[f"N2_s{s}"] = (s3, bl["fusion"], float(bl["s3_threshold"]))
        s3h = joblib.load(OUT_DIR / "impF_s3.joblib"); blh = joblib.load(OUT_DIR / "impF_fusion.joblib")
        c.targets["hardened_s42"] = (s3h, blh["fusion"], float(blh["s3_threshold"]))
    else:
        import c18_common as C, c18_c2 as C2
        c.OUT = C.OUT_DIR; c.pre = "c18_n4"
        c.cols = C.feature_columns(); c.I = {col: i for i, col in enumerate(c.cols)}
        c.rs, c.rsm = C.read_split, C.read_split_meta
        c.det = C.C18Detectors(c.cols, c.I)
        c.s2 = joblib.load(C.OUT_DIR / "c18_c2_s2aug.joblib"); c.det.s2 = c.s2; c.det.s2i = [c.I[x] for x in c.s2.feature_names_in_]
        c.fuse = C2.fused_score
        c.s2i = c.det.s2i
        c.level1 = lambda bb: (lambda t: (list(t[0]),) + tuple(t[1:]))(C2.level1_seed_2018(bb, c.I))
        c.targets = {}
        for s in N2_SEEDS:
            s3 = joblib.load(C.OUT_DIR / f"c18_n2_s3_seed{s}.joblib"); bl = joblib.load(C.OUT_DIR / f"c18_n2_fusion_seed{s}.joblib")
            c.targets[f"N2_s{s}"] = (s3, bl["fusion"], float(bl["s3_threshold"]))
        s3h = joblib.load(C.OUT_DIR / "c18_f_s3.joblib"); blh = joblib.load(C.OUT_DIR / "c18_f_fusion.joblib")
        c.targets["hardened_s42"] = (s3h, blh["fusion"], float(blh["s3_threshold"]))
        c._C = C

    I = c.I
    # sanitation range from train attack flows
    att = c.rs("timing_train_attack", c.cols).to_numpy("float64")
    c.att_lab = c.rsm("timing_train_attack")["Label"].to_numpy()
    _fa = np.where(np.isfinite(att), att, np.nan); c.cmin = np.nanmin(_fa, 0); c.cmax = np.nanmax(_fa, 0)
    c.att_s = c.san(att)
    # RF type classifier
    Xtr, Xte, ytr, yte = train_test_split(c.att_s, c.att_lab, test_size=0.3, random_state=SEED, stratify=c.att_lab)
    c.rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED, class_weight="balanced_subsample").fit(Xtr, ytr)
    c.classes = list(c.rf.classes_); c.cls_idx = {x: i for i, x in enumerate(c.classes)}
    c.rf_acc = round(float(accuracy_score(yte, c.rf.predict(Xte))), 4)
    c.Xte, c.yte = Xte, yte
    c.DEF = [x for x in DEF if x in I]; c.DEFI = [I[x] for x in c.DEF]
    # per-type top-5 defining features via one-vs-rest RF importances (Knob A only; skippable to save RAM)
    c.top5 = {}
    if not os.environ.get("N5_SKIP_TOP5"):
        for t in set(c.att_lab):
            yb = (c.att_lab == t).astype(int)
            if yb.sum() < 2: c.top5[t] = c.DEFI[:5]; continue
            rfb = RandomForestClassifier(n_estimators=60, n_jobs=-1, random_state=SEED, class_weight="balanced").fit(c.att_s, yb)
            c.top5[t] = [int(j) for j in np.argsort(rfb.feature_importances_)[::-1][:5]]
    # per-type envelopes at the required widths
    c.env = {w: {} for w in BWIDTHS if w != "type_only"}
    c.globrange = {}
    for t in set(c.att_lab):
        rows = c.att_s[c.att_lab == t][:, c.DEFI]
        lo1, hi1 = np.percentile(rows, 1, 0), np.percentile(rows, 99, 0)
        lo01, hi01 = np.percentile(rows, 0.1, 0), np.percentile(rows, 99.9, 0)
        ctr = (lo1 + hi1) / 2.0; half = (hi1 - lo1) / 2.0
        c.env["1_99"][t] = (lo1, hi1)
        c.env["0.1_99.9"][t] = (lo01, hi01)
        c.env["x2"][t] = (ctr - 2 * half, ctr + 2 * half)
        c.env["x4"][t] = (ctr - 4 * half, ctr + 4 * half)
        c.globrange[t] = (rows.min(0), rows.max(0))
    return c


def _san(c, M): return np.clip(np.nan_to_num(np.array(M, float), nan=0.0, posinf=1e300, neginf=-1e300), c.cmin, c.cmax)
Ctx.san = lambda self, M: _san(self, M)


def type_pass(c, raw, labels):
    proba = c.rf.predict_proba(c.san(raw)); out = np.zeros(len(labels), bool)
    for k, l in enumerate(labels):
        j = c.cls_idx.get(l); out[k] = (proba[k, j] >= 0.5) if j is not None else False
    return out


def ext_valid(c, raw):
    av = any_violation(pd.DataFrame(raw, columns=c.cols))
    av = av.to_numpy() if hasattr(av, "to_numpy") else np.asarray(av)
    return ~av


def envelope_pass(c, raw, labels, width):
    rs = c.san(raw)[:, c.DEFI]
    lo = np.vstack([c.env[width].get(l, (np.full(len(c.DEFI), -np.inf),))[0] for l in labels])
    hi = np.vstack([c.env[width][l][1] if l in c.env[width] else np.full(len(c.DEFI), np.inf) for l in labels])
    tol = 1e-6 * np.maximum(np.abs(lo), np.abs(hi)) + 1e-6
    return ((rs >= lo - tol) & (rs <= hi + tol)).all(1)


def build_perflow(c, base, labels, X):
    """Per-row lo/hi on that row's top-5 defining features, within +/- X relative of original."""
    N = len(base); idx = np.zeros((N, 5), int); v0 = np.zeros((N, 5))
    for i, l in enumerate(labels):
        ti = c.top5.get(l, c.DEFI[:5]); idx[i] = ti; v0[i] = base[i, ti]
    lo = v0 - X * np.abs(v0); hi = v0 + X * np.abs(v0)
    return idx, lo, hi


def perflow_pass(c, raw, perflow):
    idx, lo, hi = perflow
    vals = np.take_along_axis(c.san(raw), idx, axis=1)
    tol = 1e-6 * np.maximum(np.abs(lo), np.abs(hi)) + 1e-6
    return ((vals >= lo - tol) & (vals <= hi + tol)).all(1)


def make_validator(c, labels, knob, level, base=None):
    """Returns pass(raw)->bool mask implementing ext-validity + type-clf + the knob/level region."""
    if knob == "A":
        perflow = build_perflow(c, base, labels, level)
        def pv(raw): return ext_valid(c, raw) & type_pass(c, raw, labels) & perflow_pass(c, raw, perflow)
    else:
        if level == "type_only":
            def pv(raw): return ext_valid(c, raw) & type_pass(c, raw, labels)
        else:
            def pv(raw): return ext_valid(c, raw) & type_pass(c, raw, labels) & envelope_pass(c, raw, labels, level)
    return pv


def fuse_score_for(c, s3, fusion, raw):
    s3i = [c.I[x] for x in s3.feature_names_in_]
    s1 = c.det.percentile(c.det.kitnet(raw))
    return c.fuse(fusion, s1, c.s2.predict_proba(raw[:, c.s2i])[:, 1], s3.predict_proba(raw[:, s3i])[:, 1])


def instrumented_wrapper(c, s3, fusion, thr, validate):
    """Scorer wrapper for the attacker: invalid candidate -> 1.0 (detected). Accumulates per-row
    counters across ALL candidates it is called on: n_eval, n_valid, n_valid_evade."""
    state = {"n_eval": None, "n_valid": None, "n_ve": None}
    def w(raw):
        sc = np.asarray(fuse_score_for(c, s3, fusion, raw), float)
        ok = validate(raw); ev = sc <= thr
        if state["n_eval"] is None:
            n = len(raw); state["n_eval"] = np.zeros(n); state["n_valid"] = np.zeros(n); state["n_ve"] = np.zeros(n)
        state["n_eval"] += 1; state["n_valid"] += ok.astype(float); state["n_ve"] += (ok & ev).astype(float)
        out = sc.copy(); out[~ok] = 1.0; return out
    return w, state


def make_builder(c, bb):
    WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
    benign = c.rs("benign_train", c.cols).to_numpy("float64")
    wlo = benign[:, [c.I[x] for x in (WF, WB)]].min(0); whi = benign[:, [c.I[x] for x in (WF, WB)]].max(0)
    if c.ds == "2017":
        btr = c.rs("benign_train", V.TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
        Itr = {x: i for i, x in enumerate(V.TCP_FLAGS + [WF, WB, PF, PB])}
        tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1); tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
        for k, (ww, pp) in enumerate(((WF, PF), (WB, PB))):
            sel = tcp_tr & (btr[:, Itr[pp]] > 0); v = btr[sel, Itr[ww]]; tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
        benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()
    else:
        tcp_lo, tcp_hi, _p5, benign_lo, benign_hi = c._C.benign_window_ranges(c.cols, c.I)
    mc, lo_m, span_m, mlo, mhi, seed = c.level1(bb)
    wlr, whr = V.per_row_window_bounds(bb, c.I, tcp_lo, tcp_hi, benign_lo, benign_hi)
    return N.ExtBuilder(bb, c.cols, c.I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed, win_lo_row=wlr, win_hi_row=whr)
