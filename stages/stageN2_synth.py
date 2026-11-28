"""Stage N2 deliverable 4: packet round-trip of the NEW consistent evasion flows (ExtBuilder attack
vs the RETRAINED impN2 hardened models) through synth v2 (m4) + Java CICFlowMeter, evaluated against
the RETRAINED models. Same tables as N1 (buildable%, feature agreement per group, tree-feats agree,
Java-extracted detection + stay-evasive), control as reference. VALIDATION ONLY.
args: ds [seed]  (seed defaults to 5, an eval seed never used in training)"""
import os, sys, json, shutil, warnings
from datetime import datetime
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(__file__); sys.path.insert(0, os.path.join(HERE, "pylibs")); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
from scapy.all import wrpcap
from stageM import synth_flow_v2, java_run_folder
from stageK1_eval import JMAP, ATTACKER_MOD
TOL = 0.10; ABS = 1.0; SEED = 42
def tlog(m): print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)

ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5

if ds == "2017":
    import imp_common as CM; from imp_common import OUT_DIR, read_split, read_split_meta
    import impR_relaxed as R, impD_adversarial_loop as D
    OUT = OUT_DIR; pre = f"impN2rt_s{seed}"
    cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = R.Detectors(cols, I); det.fusion_b = R.fit_fusion_b(det, det.s3b)
    s2 = joblib.load(OUT / "impD_round2_s2.joblib")
    s3 = joblib.load(OUT / f"impN2_s3_seed{seed}.joblib")
    blob = joblib.load(OUT / f"impN2_fusion_seed{seed}.joblib"); fusionN2 = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = D.fused_score
    NEW = {"H0": OUT / f"impN2_s{seed}_fusion_H0_q200.npy", "H2": OUT / f"impN2_s{seed}_fusion_H2_q200.npy"}
    CTRL = (OUT / "impM_control_sim_m4.npy", OUT / "impM_control_ext_m4.npy")
    FUS = {"original_fusion": (lambda M: det.original_fmax(M), float(det.thr_fmax)),
           "improved_undef_fusion": (lambda M: det.improved_b(M), float(det.fusion_b["threshold"])),
           "retrained_hardened_fusion": (None, float(fusionN2["threshold"]))}
else:
    import c18_common as C, c18_c2 as C2; from c18_common import read_split, read_split_meta
    OUT = C.OUT_DIR; pre = f"c18_n2rt_s{seed}"
    cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = C.C18Detectors(cols, I)
    s2 = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2; det.s2i = [I[c] for c in s2.feature_names_in_]
    s3 = joblib.load(OUT / f"c18_n2_s3_seed{seed}.joblib")
    blob = joblib.load(OUT / f"c18_n2_fusion_seed{seed}.joblib"); fusionN2 = blob["fusion"]; s3_thr = float(blob["s3_threshold"])
    fuse = C2.fused_score
    NEW = {"H0": OUT / f"c18_n2_s{seed}_fusion_H0_q200.npy", "H2": OUT / f"c18_n2_s{seed}_fusion_H2_q200.npy"}
    CTRL = (OUT / "c18_m_control_sim_m4.npy", OUT / "c18_m_control_ext_m4.npy")
    FUS = {"retrained_hardened_fusion": (None, float(fusionN2["threshold"]))}

s2i = [I[c] for c in s2.feature_names_in_]; s3i = [I[c] for c in s3.feature_names_in_]
thr_kit = float(getattr(det, "thr_kit", 0.99)); fus_thr = float(fusionN2["threshold"])
grpA = [c for c in cols if c in set(s2.feature_names_in_) | set(s3.feature_names_in_)]
grpB = [c for c in cols if c in ATTACKER_MOD]; grpC = [c for c in cols if c not in set(grpA) | set(grpB)]
treefeats = sorted(set(s2.feature_names_in_) | set(s3.feature_names_in_)); s3feats = list(s3.feature_names_in_)

# eval base/labels: SAME stratified sampling as stageN2 (ASEED=42, n3=3000)
meta = read_split_meta("fusion_val_attack"); cc = meta["Label"].value_counts(); nm = len(meta); P = []
for lab, c_ in cc.items(): P.append(meta[meta["Label"] == lab].sample(n=min(int(c_), max(5, round(3000 * c_ / nm))), random_state=SEED))
ids = set(pd.concat(P)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
labels = km.iloc[order]["Label"].to_numpy()
full = read_split("fusion_val_attack", cols).to_numpy("float64"); _ff = np.where(np.isfinite(full), full, np.nan)
cmin = np.nanmin(_ff, 0); cmax = np.nanmax(_ff, 0)
def san(M): return np.clip(np.nan_to_num(np.array(M, float), nan=0.0, posinf=1e300, neginf=-1e300), cmin, cmax)
def flags_of(M):
    M = san(M); s1 = det.percentile(det.kitnet(M)); p2 = s2.predict_proba(M[:, s2i])[:, 1]; p3 = s3.predict_proba(M[:, s3i])[:, 1]
    out = {"kitnet": s1 > thr_kit, "timing_tree": p2 > 0.5, "retrained_hardened_tree": p3 > s3_thr}
    for nm2, (sc, thr) in FUS.items(): out[nm2] = (fuse(fusionN2, s1, p2, p3) if nm2 == "retrained_hardened_fusion" else sc(M)) > thr
    return out
SRCP, PF, PB = 'Src Port', 'Total Fwd Packet', 'Total Bwd packets'

report = {"dataset": ds, "eval_seed": seed, "attack_target": "retrained_hardened_fusion", "attackers": {}}
for atk, path in NEW.items():
    if not os.path.exists(path):
        report["attackers"][atk] = {"error": f"attack array missing: {path}"}; continue
    ev = np.load(path)
    if len(ev) != len(labels):
        report["attackers"][atk] = {"error": f"len mismatch ev {len(ev)} labels {len(labels)}"}; continue
    pdir = os.path.join(HERE, f"{pre}_{atk}_pcaps"); csvd = os.path.join(HERE, f"{pre}_{atk}_csv")
    for dd in (pdir, csvd):
        if os.path.isdir(dd): shutil.rmtree(dd)
        os.makedirs(dd)
    mani = []; built = 0
    for lab in pd.unique(labels):
        sel = list(np.where(labels == lab)[0])
        if not sel: continue
        safe = str(lab).replace(" ", "").replace("/", "-"); pk_all = []; t0 = 1e9
        pth = os.path.join(pdir, f"{pre}_{atk}_{safe}.pcap")
        for r in sel:
            rr = []
            pk, ok = synth_flow_v2(ev[r], I, 1024 + (r % 60000), int(round(ev[r][I['Destination Port']])) or 80, t0, rr)
            if not ok: continue
            built += 1
            mani.append({"orig_row": int(r), "src_port": 1024 + (r % 60000), "pcap": os.path.basename(pth)}); pk_all.extend(pk); t0 += 200.0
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
    rec = {"n": int(len(ev)), "buildable": built, "buildable_pct": round(100 * built / len(ev), 1), "n_aligned": len(ext_rows)}
    if ext_rows:
        ext = np.array(ext_rows); sim = ev[np.array(orig)]
        def wshare(feats):
            idx = [I[c] for c in feats]; w = np.abs(ext[:, idx] - sim[:, idx]) <= TOL * np.abs(sim[:, idx]) + ABS
            return round(float(w.mean()), 4)
        rec["within_tol"] = {"a_tree": wshare(grpA), "b_attacker_mod": wshare(grpB), "c_rest": wshare(grpC), "all77": wshare(list(cols))}
        ta = (np.abs(ext[:, [I[c] for c in treefeats]] - sim[:, [I[c] for c in treefeats]]) <= TOL * np.abs(sim[:, [I[c] for c in treefeats]]) + ABS).all(1)
        s3a = (np.abs(ext[:, [I[c] for c in s3feats]] - sim[:, [I[c] for c in s3feats]]) <= TOL * np.abs(sim[:, [I[c] for c in s3feats]]) + ABS).all(1)
        rec["tree_feats_all_agree_frac"] = round(float(ta.mean()), 4); rec["s3_feats_all_agree_frac"] = round(float(s3a.mean()), 4)
        fs, fe = flags_of(sim), flags_of(ext); rec["models"] = {}
        for k in fs:
            e = {"sim_detect": round(float(fs[k].mean()), 4), "ext_detect": round(float(fe[k].mean()), 4)}
            if k in FUS:
                se = ~fs[k]; ee = ~fe[k]; nev = int(se.sum())
                e["stay_evasive_frac"] = round(float((se & ee).sum() / nev), 4) if nev else None; e["sim_evaders"] = nev
            rec["models"][k] = e
    report["attackers"][atk] = rec
    tlog(f"{atk}: buildable {rec['buildable_pct']}% aligned {rec['n_aligned']}")

if os.path.exists(CTRL[0]):
    cs = np.load(CTRL[0]); ce = np.load(CTRL[1]); fs, fe = flags_of(cs), flags_of(ce)
    report["control_reference"] = {k: {"sim_detect": round(float(fs[k].mean()), 4), "ext_detect": round(float(fe[k].mean()), 4)} for k in fs}
report["free_disk_GB"] = round(shutil.disk_usage("C:/").free / 1e9, 2)
(OUT / f"{pre}_summary.txt").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=1, default=str))
