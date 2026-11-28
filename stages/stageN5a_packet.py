"""Stage N5a packet check: synth v2 + Java CICFlowMeter on E's envelope-1-99 seed-5 evaders.
Report buildable share, feature agreement per group, Java-extracted detection + stay-evasive vs the
N2 retrained seed-5 fusion, with the control as reference.  args: ds"""
import os, sys, json, shutil, warnings
from datetime import datetime
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(__file__); sys.path.insert(0, os.path.join(HERE, "pylibs")); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
from scapy.all import wrpcap
from stageM import synth_flow_v2, java_run_folder
from stageK1_eval import JMAP, ATTACKER_MOD
TOL = 0.10; ABS = 1.0
def tlog(m): print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)
ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
ESEED = 5

if ds == "2017":
    import imp_common as CM; from imp_common import OUT_DIR
    import impR_relaxed as R, impD_adversarial_loop as D
    OUT = OUT_DIR; pre = "impN5"
    cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = R.Detectors(cols, I)
    s2 = joblib.load(OUT / "impD_round2_s2.joblib"); s3 = joblib.load(OUT / f"impN2_s3_seed{ESEED}.joblib")
    blob = joblib.load(OUT / f"impN2_fusion_seed{ESEED}.joblib"); fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = D.fused_score
    CTRL = (OUT / "impM_control_sim_m4.npy", OUT / "impM_control_ext_m4.npy")
else:
    import c18_common as C, c18_c2 as C2
    OUT = C.OUT_DIR; pre = "c18_n5"
    cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = C.C18Detectors(cols, I)
    s2 = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2; det.s2i = [I[c] for c in s2.feature_names_in_]
    s3 = joblib.load(OUT / f"c18_n2_s3_seed{ESEED}.joblib")
    blob = joblib.load(OUT / f"c18_n2_fusion_seed{ESEED}.joblib"); fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = C2.fused_score
    CTRL = (OUT / "c18_m_control_sim_m4.npy", OUT / "c18_m_control_ext_m4.npy")

s2i = [I[c] for c in s2.feature_names_in_]; s3i = [I[c] for c in s3.feature_names_in_]
fus_thr = float(fusion["threshold"]); thr_kit = float(getattr(det, "thr_kit", 0.99))
EV = OUT / f"{pre}_E_evaders_B_1_99_s5.npy"; LB = OUT / f"{pre}_E_evaders_B_1_99_s5_labels.npy"
ev = np.load(EV); labels = np.load(LB, allow_pickle=True)
grpA = [c for c in cols if c in set(s2.feature_names_in_) | set(s3.feature_names_in_)]
grpB = [c for c in cols if c in ATTACKER_MOD]; grpC = [c for c in cols if c not in set(grpA) | set(grpB)]
treefeats = sorted(set(s2.feature_names_in_) | set(s3.feature_names_in_))
# sanitation
full = (CM.read_split if ds == "2017" else C.read_split)("fusion_val_attack", cols).to_numpy("float64")
_ff = np.where(np.isfinite(full), full, np.nan); cmin = np.nanmin(_ff, 0); cmax = np.nanmax(_ff, 0)
def san(M): return np.clip(np.nan_to_num(np.array(M, float), nan=0.0, posinf=1e300, neginf=-1e300), cmin, cmax)
def flags(M):
    M = san(M); s1 = det.percentile(det.kitnet(M)); p2 = s2.predict_proba(M[:, s2i])[:, 1]; p3 = s3.predict_proba(M[:, s3i])[:, 1]
    return {"kitnet": s1 > thr_kit, "hardened_tree": p3 > s3_thr, "N2_fusion": fuse(fusion, s1, p2, p3) > fus_thr}
SRCP, PF, PB = 'Src Port', 'Total Fwd Packet', 'Total Bwd packets'

pdir = os.path.join(HERE, f"{pre}_Epkt_pcaps"); csvd = os.path.join(HERE, f"{pre}_Epkt_csv")
for dd in (pdir, csvd):
    if os.path.isdir(dd): shutil.rmtree(dd)
    os.makedirs(dd)
mani = []; built = 0
for lab in pd.unique(labels):
    sel = list(np.where(labels == lab)[0])
    if not sel: continue
    safe = str(lab).replace(" ", "").replace("/", "-"); pk_all = []; t0 = 1e9
    pth = os.path.join(pdir, f"{pre}_{safe}.pcap")
    for r in sel:
        rr = []
        pk, ok = synth_flow_v2(ev[r], I, 1024 + (r % 60000), int(round(ev[r][I['Destination Port']])) or 80, t0, rr)
        if not ok: continue
        built += 1; mani.append({"orig_row": int(r), "src_port": 1024 + (r % 60000), "pcap": os.path.basename(pth)}); pk_all.extend(pk); t0 += 200.0
    if pk_all: wrpcap(pth, pk_all)
mani = pd.DataFrame(mani); java_run_folder(pdir, csvd)
ext_rows, orig = [], []
for pcap_name, grp in mani.groupby("pcap"):
    csvp = os.path.join(csvd, pcap_name + "_Flow.csv")
    if not os.path.exists(csvp): continue
    d = pd.read_csv(csvp)
    if len(d) == 0: continue
    d[SRCP] = pd.to_numeric(d[SRCP], errors="coerce").astype("Int64")
    d["_np"] = pd.to_numeric(d[PF], errors="coerce").fillna(0) + pd.to_numeric(d[PB], errors="coerce").fillna(0)
    dd2 = d.sort_values("_np").drop_duplicates(SRCP, keep="last").set_index(SRCP)
    for _, mr in grp.iterrows():
        spv = int(mr["src_port"])
        if spv not in dd2.index: continue
        e = dd2.loc[spv]; vec = np.zeros(len(cols))
        for j, c2 in enumerate(cols):
            v = e.get(JMAP[c2], 0.0); vec[j] = float(v) if pd.notna(v) else 0.0
        ext_rows.append(vec); orig.append(int(mr["orig_row"]))
rep = {"dataset": ds, "n_evaders": int(len(ev)), "buildable": built, "buildable_pct": round(100 * built / max(len(ev), 1), 1), "n_aligned": len(ext_rows)}
if ext_rows:
    ext = np.array(ext_rows); sim = ev[np.array(orig)]
    def wshare(feats):
        idx = [I[c] for c in feats]; w = np.abs(ext[:, idx] - sim[:, idx]) <= TOL * np.abs(sim[:, idx]) + ABS
        return round(float(w.mean()), 4)
    rep["within_tol"] = {"a_tree": wshare(grpA), "b_attacker_mod": wshare(grpB), "c_rest": wshare(grpC), "all77": wshare(list(cols))}
    ta = (np.abs(ext[:, [I[c] for c in treefeats]] - sim[:, [I[c] for c in treefeats]]) <= TOL * np.abs(sim[:, [I[c] for c in treefeats]]) + ABS).all(1)
    rep["tree_feats_all_agree_frac"] = round(float(ta.mean()), 4)
    fs, fe = flags(sim), flags(ext); rep["models"] = {}
    for k in fs:
        e = {"sim_detect": round(float(fs[k].mean()), 4), "ext_detect": round(float(fe[k].mean()), 4)}
        if k == "N2_fusion":
            se = ~fs[k]; ee = ~fe[k]; nev = int(se.sum()); e["stay_evasive_frac"] = round(float((se & ee).sum() / nev), 4) if nev else None; e["sim_evaders"] = nev
        rep["models"][k] = e
if os.path.exists(CTRL[0]):
    cs = np.load(CTRL[0]); ce = np.load(CTRL[1]); fs, fe = flags(cs), flags(ce)
    rep["control_reference"] = {k: {"sim_detect": round(float(fs[k].mean()), 4), "ext_detect": round(float(fe[k].mean()), 4)} for k in fs}
rep["free_disk_GB"] = round(shutil.disk_usage("C:/").free / 1e9, 2)
(OUT / f"{pre}a_packet.txt").write_text(json.dumps(rep, indent=2, default=str))
print(json.dumps(rep, indent=1, default=str)); tlog("N5a packet done")
