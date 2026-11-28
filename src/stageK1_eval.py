"""Stage K1: rerun J3-J6 with the OFFICIAL Java CICFlowMeter-V4 (built this session) as the
PRIMARY extractor, replacing the pip Python reimplementation. VALIDATION ONLY.

Same flows, same manifests, same simulated arrays, same frozen models/thresholds as Stage J.
The ONLY changes vs stageJ_eval.py:
  * extractor = Java CICFlowMeter (dist/CICFlowMeter-4.0), run on the SAME pcaps.
  * column map = Java-CFM V4 headers (differ from pip); TIME SCALE = 1 (Java emits microseconds,
    like the dataset -- pip needed x1e6).
  * join accounting: per simulated flow, how many extracted flows (exactly 1 / split>1 / lost 0).
  * J5 evaluated for the original fusion, the improved undefended fusion AND the hardened fusion
    (2017); 2018 keeps the hardened fusion (no original/improved-undef fusion exists for 2018).
No thresholds or models are changed.

args: ds(2017|2018)  mode(run|smoke)
"""
import os, sys, json, time, shutil, subprocess, warnings
from datetime import datetime
import numpy as np, pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "pylibs")); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import joblib
from stageJ_build import synth_flow                       # reuse the J2 synthesiser (identical pcaps)

TOL = 0.10; ABS_FLOOR = 1.0; SEED = 42
JDK  = r"<REPO_SRC>/cfm_install/jdk/jdk1.8.0_514"
DIST = r"<REPO_SRC>/cfm_install/dist/CICFlowMeter-4.0"
PROJ = r"<REPO_ROOT>"
SCRATCH_CSV = r"<REPO_SRC>/cfm_csv_java"
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:7.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

# dataset feature -> Java-CFM V4 column.  Java emits microseconds => no time rescale (scale 1).
JMAP = {
 'Destination Port':'Dst Port','Flow Duration':'Flow Duration',
 'Total Fwd Packets':'Total Fwd Packet','Total Backward Packets':'Total Bwd packets',
 'Total Length of Fwd Packets':'Total Length of Fwd Packet','Total Length of Bwd Packets':'Total Length of Bwd Packet',
 'Fwd Packet Length Max':'Fwd Packet Length Max','Fwd Packet Length Min':'Fwd Packet Length Min',
 'Fwd Packet Length Mean':'Fwd Packet Length Mean','Fwd Packet Length Std':'Fwd Packet Length Std',
 'Bwd Packet Length Max':'Bwd Packet Length Max','Bwd Packet Length Min':'Bwd Packet Length Min',
 'Bwd Packet Length Mean':'Bwd Packet Length Mean','Bwd Packet Length Std':'Bwd Packet Length Std',
 'Flow Bytes/s':'Flow Bytes/s','Flow Packets/s':'Flow Packets/s',
 'Flow IAT Mean':'Flow IAT Mean','Flow IAT Std':'Flow IAT Std','Flow IAT Max':'Flow IAT Max','Flow IAT Min':'Flow IAT Min',
 'Fwd IAT Total':'Fwd IAT Total','Fwd IAT Mean':'Fwd IAT Mean','Fwd IAT Std':'Fwd IAT Std',
 'Fwd IAT Max':'Fwd IAT Max','Fwd IAT Min':'Fwd IAT Min',
 'Bwd IAT Total':'Bwd IAT Total','Bwd IAT Mean':'Bwd IAT Mean','Bwd IAT Std':'Bwd IAT Std',
 'Bwd IAT Max':'Bwd IAT Max','Bwd IAT Min':'Bwd IAT Min',
 'Fwd PSH Flags':'Fwd PSH Flags','Bwd PSH Flags':'Bwd PSH Flags','Fwd URG Flags':'Fwd URG Flags','Bwd URG Flags':'Bwd URG Flags',
 'Fwd Header Length':'Fwd Header Length','Bwd Header Length':'Bwd Header Length',
 'Fwd Packets/s':'Fwd Packets/s','Bwd Packets/s':'Bwd Packets/s',
 'Min Packet Length':'Packet Length Min','Max Packet Length':'Packet Length Max',
 'Packet Length Mean':'Packet Length Mean','Packet Length Std':'Packet Length Std','Packet Length Variance':'Packet Length Variance',
 'FIN Flag Count':'FIN Flag Count','SYN Flag Count':'SYN Flag Count','RST Flag Count':'RST Flag Count',
 'PSH Flag Count':'PSH Flag Count','ACK Flag Count':'ACK Flag Count','URG Flag Count':'URG Flag Count',
 'CWE Flag Count':'CWR Flag Count','ECE Flag Count':'ECE Flag Count',
 'Down/Up Ratio':'Down/Up Ratio','Average Packet Size':'Average Packet Size',
 'Avg Fwd Segment Size':'Fwd Segment Size Avg','Avg Bwd Segment Size':'Bwd Segment Size Avg',
 'Fwd Avg Bytes/Bulk':'Fwd Bytes/Bulk Avg','Fwd Avg Packets/Bulk':'Fwd Packet/Bulk Avg','Fwd Avg Bulk Rate':'Fwd Bulk Rate Avg',
 'Bwd Avg Bytes/Bulk':'Bwd Bytes/Bulk Avg','Bwd Avg Packets/Bulk':'Bwd Packet/Bulk Avg','Bwd Avg Bulk Rate':'Bwd Bulk Rate Avg',
 'Subflow Fwd Packets':'Subflow Fwd Packets','Subflow Fwd Bytes':'Subflow Fwd Bytes',
 'Subflow Bwd Packets':'Subflow Bwd Packets','Subflow Bwd Bytes':'Subflow Bwd Bytes',
 'Init_Win_bytes_forward':'FWD Init Win Bytes','Init_Win_bytes_backward':'Bwd Init Win Bytes',
 'act_data_pkt_fwd':'Fwd Act Data Pkts','min_seg_size_forward':'Fwd Seg Size Min',
 'Active Mean':'Active Mean','Active Std':'Active Std','Active Max':'Active Max','Active Min':'Active Min',
 'Idle Mean':'Idle Mean','Idle Std':'Idle Std','Idle Max':'Idle Max','Idle Min':'Idle Min',
}
ATTACKER_MOD = [
 'Init_Win_bytes_forward','Init_Win_bytes_backward','Total Length of Fwd Packets','Total Length of Bwd Packets',
 'Subflow Fwd Bytes','Subflow Bwd Bytes','Total Fwd Packets','Total Backward Packets',
 'Subflow Fwd Packets','Subflow Bwd Packets','Flow IAT Mean','Flow IAT Std','Flow IAT Max','Flow IAT Min',
 'Fwd IAT Total','Fwd IAT Mean','Fwd IAT Std','Fwd IAT Max','Fwd IAT Min',
 'Bwd IAT Total','Bwd IAT Mean','Bwd IAT Std','Bwd IAT Max','Bwd IAT Min']

PKTS_FWD, PKTS_BWD, SRCP = 'Total Fwd Packet', 'Total Bwd packets', 'Src Port'


def java_run_folder(pcap_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ, JAVA_HOME=JDK)
    cmd = [JDK + "/bin/java.exe", f"-Djava.library.path={DIST}/lib/native",
           "-cp", f"{DIST}/lib/*", "cic.cs.unb.ca.ifm.Cmd", pcap_dir, out_dir]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        tlog("JAVA CFM STDERR:\n" + (r.stderr or "")[-1500:])
    return r.returncode


def read_java_csv(csv_path):
    if not os.path.exists(csv_path):
        return None
    d = pd.read_csv(csv_path)
    if len(d) == 0:
        return None
    for col in (SRCP, PKTS_FWD, PKTS_BWD):
        if col not in d.columns:
            tlog(f"MISSING COL {col} in {os.path.basename(csv_path)}"); return None
    d[SRCP] = pd.to_numeric(d[SRCP], errors="coerce").astype("Int64")
    d["_np"] = pd.to_numeric(d[PKTS_FWD], errors="coerce").fillna(0) + pd.to_numeric(d[PKTS_BWD], errors="coerce").fillna(0)
    return d


def align(d, manifest_rows, cols):
    """Return (ext 77-matrix, orig_rows, join_counts) aligning extracted flows to manifest by Src Port.
    join_counts = dict(exact1, split, lost) over the manifest src_ports in this pcap."""
    raw_counts = d.groupby(SRCP).size()
    dd = d.sort_values("_np").drop_duplicates(SRCP, keep="last").set_index(SRCP)
    exact1 = split = lost = 0
    rows, orig = [], []
    for _, mr in manifest_rows.iterrows():
        sp = int(mr["src_port"])
        c = int(raw_counts.get(sp, 0))
        if c == 0:
            lost += 1; continue
        elif c == 1:
            exact1 += 1
        else:
            split += 1
        e = dd.loc[sp]
        vec = np.zeros(len(cols))
        for j, c2 in enumerate(cols):
            v = e.get(JMAP[c2], 0.0)
            vec[j] = float(v) if pd.notna(v) else 0.0
        rows.append(vec); orig.append(int(mr["orig_row"]))
    ext = np.array(rows) if rows else None
    return ext, (np.array(orig) if orig else None), {"exact1": exact1, "split": split, "lost": lost}


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
    mode = sys.argv[2] if len(sys.argv) > 2 else "run"
    smoke = (mode == "smoke")
    free0 = shutil.disk_usage("C:/").free / 1e9
    tlog(f"{ds}: free disk {free0:.2f} GB  (extractor = Java CICFlowMeter-V4)")
    if free0 < 3.0:
        print("ABORT: free disk < 3 GB"); return

    assert set(JMAP) and len(JMAP) == 77, f"JMAP has {len(JMAP)} entries"

    if ds == "2017":
        import imp_common as CM
        from imp_common import OUT_DIR, read_split_meta, read_split
        import impR_relaxed as R, impD_adversarial_loop as D
        OUT = OUT_DIR; pre = "impJ"; src_csv = os.path.join(SCRATCH_CSV, "impJ"); proj_csv = os.path.join(PROJ, "results_improved", "impJ_cfm_java")
        cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        det = R.Detectors(cols, I); det.fusion_b = R.fit_fusion_b(det, det.s3b)
        s2 = joblib.load(OUT / "impD_round2_s2.joblib")
        blob = joblib.load(OUT / "impF_fusion.joblib"); s3 = joblib.load(OUT / "impF_s3.joblib")
        fusionF = blob["fusion"]; s3_thr = float(blob["s3_threshold"]); fuse = D.fused_score
        FUSIONS = {
            "original_fusion":        (lambda M: det.original_fmax(M), float(det.thr_fmax)),
            "improved_undef_fusion":  (lambda M: det.improved_b(M),    float(det.fusion_b["threshold"])),
            "hardened_fusion":        (None, float(fusionF["threshold"])),  # computed from s1/p2/p3
        }
    else:
        import c18_common as C, c18_c2 as C2
        from c18_common import read_split_meta, read_split
        OUT = C.OUT_DIR; pre = "c18_j"; src_csv = os.path.join(SCRATCH_CSV, "c18_j"); proj_csv = os.path.join(PROJ, "results2018", "c18_j_cfm_java")
        cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        det = C.C18Detectors(cols, I)
        s2 = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2; det.s2i = [I[c] for c in s2.feature_names_in_]
        blob = joblib.load(OUT / "c18_f_fusion.joblib"); s3 = joblib.load(OUT / "c18_f_s3.joblib")
        fusionF = blob["fusion"]; s3_thr = float(blob["s3_threshold"]); fuse = C2.fused_score
        FUSIONS = {"hardened_fusion": (None, float(fusionF["threshold"]))}  # 2017-only for orig/improved

    s2i = [I[c] for c in s2.feature_names_in_]; s3i = [I[c] for c in s3.feature_names_in_]
    thr_kit = float(getattr(det, "thr_kit", 0.99)); fus_thr = float(fusionF["threshold"])

    # feature groups (identical to Stage J)
    detector_feats = sorted(set(s2.feature_names_in_) | set(s3.feature_names_in_))
    a = [c for c in cols if c in detector_feats]
    b = [c for c in cols if c in ATTACKER_MOD]
    ab = set(a) | set(b); c_rest = [c for c in cols if c not in ab]
    tlog(f"groups a={len(a)} b={len(b)} c={len(c_rest)}")

    # ---- copy evasion Java CSVs into the project (python write; CFA allows this) ----
    os.makedirs(proj_csv, exist_ok=True)
    ncopy = 0
    for fn in os.listdir(src_csv):
        if fn.endswith(".csv"):
            shutil.copyfile(os.path.join(src_csv, fn), os.path.join(proj_csv, fn)); ncopy += 1
    tlog(f"copied {ncopy} evasion CSVs -> {proj_csv}")

    manifest = pd.read_parquet(OUT / f"{pre}_manifest.parquet")
    sim = {atk: np.load(OUT / f"{pre}_sim_{atk}.npy") for atk in ("H0", "H2")}

    # ---- build control pcaps (original unmodified flows, same SEED stratification) ----
    meta = read_split_meta("fusion_val_attack")
    counts = meta["Label"].value_counts(); n = len(meta); parts = []
    for lab, cnt in counts.items():
        k = min(int(cnt), max(5, round(3000 * cnt / n)))
        parts.append(meta[meta["Label"] == lab].sample(n=k, random_state=SEED))
    ids = set(pd.concat(parts)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
    km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    full_mat = read_split("fusion_val_attack", cols).to_numpy("float64")
    base = full_mat[keep][order]
    labels = km.iloc[order]["Label"].to_numpy()
    _ff = np.where(np.isfinite(full_mat), full_mat, np.nan)
    cmin = np.nanmin(_ff, 0); cmax = np.nanmax(_ff, 0)   # dataset per-column range (inf were dropped in cleaning)

    from scapy.all import wrpcap
    ctrl_pdir = os.path.join(HERE, f"{pre}_K1_ctrl_pcaps"); os.makedirs(ctrl_pdir, exist_ok=True)
    ctrl_csv  = os.path.join(HERE, f"{pre}_K1_ctrl_csv");   os.makedirs(ctrl_csv, exist_ok=True)
    cmani = []; caps = {"max_pkts": 20000, "hits": 0}
    uniq_types = list(pd.unique(labels))
    if smoke:
        uniq_types = uniq_types[:3]
    for lab in uniq_types:
        sel = np.where(labels == lab)[0]
        if smoke:
            sel = sel[:20]
        safe = str(lab).replace(" ", "").replace("/", "-")
        pth = os.path.join(ctrl_pdir, f"{pre}_ctrl_{safe}.pcap"); pk_all = []; t0 = 1e9; fid = 0
        for r in sel:
            pk, sp, dp, nf, nb = synth_flow(base[r], I, fid, t0, caps)
            cmani.append({"label": lab, "orig_row": int(r), "src_port": sp, "pcap": os.path.basename(pth)})
            pk_all.extend(pk); t0 += 100.0; fid += 1
        if pk_all:
            wrpcap(pth, pk_all)
    cmani = pd.DataFrame(cmani)
    tlog(f"control pcaps built ({len(cmani)} flows); running Java CFM ...")
    rc = java_run_folder(ctrl_pdir, ctrl_csv)
    tlog(f"Java CFM on control rc={rc}")
    # copy control CSVs into project too
    cpj = os.path.join(proj_csv, "control")
    os.makedirs(cpj, exist_ok=True)
    for fn in os.listdir(ctrl_csv):
        if fn.endswith(".csv"):
            shutil.copyfile(os.path.join(ctrl_csv, fn), os.path.join(cpj, fn))

    # ---- J3: load extracted CSVs + align to manifest ----
    def collect(mani, csv_dir, sim_lookup):
        ext_list, sim_list = [], []; jc = {"exact1": 0, "split": 0, "lost": 0}; n_raw = 0
        for pcap_name, grp in mani.groupby("pcap"):
            csvp = os.path.join(csv_dir, pcap_name + "_Flow.csv")
            d = read_java_csv(csvp)
            if d is None:
                jc["lost"] += len(grp); continue
            n_raw += len(d)
            em, orig, c = align(d, grp, cols)
            for kk in jc: jc[kk] += c[kk]
            if em is None:
                continue
            ext_list.append(em); sim_list.append(sim_lookup(orig))
        if not ext_list:
            return None, None, jc, n_raw
        return np.vstack(ext_list), np.vstack(sim_list), jc, n_raw

    groups = {}; joinstats = {}
    for atk in ("H0", "H2"):
        m = manifest[manifest["attacker"] == atk]
        if smoke:
            m = m.groupby("label").head(20)
        sim_by_orig = {int(o): sim[atk][k] for k, o in enumerate(
            manifest[manifest["attacker"] == atk]["orig_row"].to_numpy())}
        ext, sm, jc, nraw = collect(m, proj_csv, lambda orig, d=sim_by_orig: np.array([d[o] for o in orig]))
        groups[atk] = (sm, ext); joinstats[atk] = {**jc, "n_sim_flows": int(len(m)), "n_extracted_raw": nraw}
        tlog(f"{atk}: aligned {0 if ext is None else len(ext)} | exact1 {jc['exact1']} split {jc['split']} lost {jc['lost']}")
    sim_ctrl_by_orig = {int(o): base[o] for o in cmani["orig_row"].to_numpy()}
    ext, sm, jc, nraw = collect(cmani, ctrl_csv, lambda orig, d=sim_ctrl_by_orig: np.array([d[o] for o in orig]))
    groups["control"] = (sm, ext); joinstats["control"] = {**jc, "n_sim_flows": int(len(cmani)), "n_extracted_raw": nraw}
    tlog(f"control: aligned {0 if ext is None else len(ext)} | exact1 {jc['exact1']} split {jc['split']} lost {jc['lost']}")

    # ---- J4 per-feature metrics ----
    def feat_metrics(simM, extM):
        rows = []
        for j, c in enumerate(cols):
            s = simM[:, j].astype(float); e = extM[:, j].astype(float)
            fin = np.isfinite(e)                       # dataset s is always finite; ext e may be inf/nan
            within = fin & (np.abs(e - s) <= TOL * np.abs(s) + ABS_FLOOR)   # non-finite counts as a miss
            if fin.any():
                relerr = np.abs(e[fin] - s[fin]) / (np.abs(s[fin]) + ABS_FLOOR)
                relmed = float(np.median(relerr))
            else:
                relmed = float("nan")
            if fin.sum() > 2 and s[fin].std() > 1e-9 and e[fin].std() > 1e-9:
                corr = float(np.corrcoef(s[fin], e[fin])[0, 1])
            else:
                corr = float("nan")
            rows.append({"feature": c, "rel_err_median": relmed, "corr": corr,
                         "within_tol_share": float(within.mean()), "nonfinite_share": float((~fin).mean())})
        return pd.DataFrame(rows)

    def group_agg(fm):
        out = {}
        for gname, feats in (("a_detector_trees", a), ("b_attacker_modified", b),
                             ("c_remaining", c_rest), ("all77", list(cols))):
            sub = fm[fm["feature"].isin(feats)]
            out[gname] = {"n_features": len(sub),
                          "rel_err_median": round(float(sub["rel_err_median"].median()), 4),
                          "corr_median": round(float(sub["corr"].median(skipna=True)), 4),
                          "within_tol_share_mean": round(float(sub["within_tol_share"].mean()), 4)}
        return out

    j4 = {}; feat_tables = {}
    for g, (simM, extM) in groups.items():
        if extM is None:
            j4[g] = {"error": "no aligned flows"}; continue
        fm = feat_metrics(simM, extM); feat_tables[g] = fm
        j4[g] = {"n_flows": int(len(extM)), "groups": group_agg(fm)}

    # ---- J5 detection sim vs ext ----
    def sanitize(M):
        # inference guard: dataset dropped inf rows at cleaning; here align+keep, so map non-finite
        # and out-of-range extraction artefacts into the trained per-column range. sim is already in range.
        M = np.nan_to_num(np.array(M, dtype="float64"), nan=0.0, posinf=1e300, neginf=-1e300)
        return np.clip(M, cmin, cmax)

    def base_scores(M):
        s1 = det.percentile(det.kitnet(M))
        p2 = s2.predict_proba(M[:, s2i])[:, 1]
        p3 = s3.predict_proba(M[:, s3i])[:, 1]
        return s1, p2, p3

    def model_flags(M):
        M = sanitize(M)                       # one guard for every model (incl. original/improved fusion)
        s1, p2, p3 = base_scores(M)
        flags = {"kitnet": s1 > thr_kit, "timing_tree": p2 > 0.5, "hardened_tree": p3 > s3_thr}
        for name, (scorer, thr) in FUSIONS.items():
            if name == "hardened_fusion":
                fs = fuse(fusionF, s1, p2, p3)
            else:
                fs = scorer(M)
            flags[name] = fs > thr
        return flags

    j5 = {}
    for g, (simM, extM) in groups.items():
        if extM is None:
            j5[g] = {"error": "no aligned flows"}; continue
        fs_sim = model_flags(simM); fs_ext = model_flags(extM)
        rec = {"n_flows": int(len(extM))}
        for k in list(fs_sim.keys()):
            sd = fs_sim[k]; ed = fs_ext[k]
            entry = {"sim_detect_rate": round(float(sd.mean()), 4),
                     "ext_detect_rate": round(float(ed.mean()), 4),
                     "agree_share": round(float((sd == ed).mean()), 4)}
            if k in FUSIONS:  # evasion accounting on each fusion
                sim_ev = ~sd; ext_ev = ~ed; n_ev = int(sim_ev.sum())
                entry["evasion"] = {"sim_evasive": n_ev,
                                    "stay_evasive": int((sim_ev & ext_ev).sum()),
                                    "became_detected": int((sim_ev & ~ext_ev).sum()),
                                    "stay_evasive_frac": round(float((sim_ev & ext_ev).sum() / n_ev), 4) if n_ev else None}
            rec[k] = entry
        j5[g] = rec

    # ---- load pip numbers for side-by-side ----
    pip = {}
    try:
        pj = json.load(open(OUT / f"{pre}_J3J6_summary.txt"))
        pip = {"J4": {g: pj["J4_per_feature_grouped"].get(g, {}).get("groups") for g in pj.get("J4_per_feature_grouped", {})},
               "J5": pj.get("J5_detection_sim_vs_ext", {})}
    except Exception as ex:
        pip = {"error": str(ex)}

    for g, fm in feat_tables.items():
        fm.to_csv(OUT / f"{pre}_K1_featurewise_{g}.csv", index=False)
    pd.DataFrame(joinstats).T.to_csv(OUT / f"{pre}_K1_joinstats.csv")

    free = shutil.disk_usage("C:/").free / 1e9
    report = {"dataset": ds, "mode": mode, "extractor": "Java CICFlowMeter-V4 (official; built this session)",
              "time_unit": "Java emits microseconds -> NO rescale (scale 1). pip had needed x1e6.",
              "tolerance": "|ext-sim| <= 0.10*|sim| + 1.0",
              "note_control": "control = original unmodified attack flows synthesised to pcap and re-extracted "
                              "with the SAME Java tool that built the dataset; residual control gap = synthesis "
                              "fidelity ceiling (packet realisation), NOT extractor mismatch.",
              "csvs_copied_to": proj_csv,
              "join_accounting": joinstats,
              "J4_per_feature_grouped_JAVA": j4,
              "J5_detection_sim_vs_ext_JAVA": j5,
              "PIP_for_comparison": pip,
              "free_disk_GB": round(free, 2)}
    (OUT / f"{pre}_K1_summary.txt").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n=== {ds} K1 (Java CICFlowMeter) ===")
    print("join:", json.dumps(joinstats, default=str))
    print("J4:", json.dumps({g: j4[g].get("groups") for g in j4}, indent=1, default=str))
    print("free disk GB:", round(free, 2)); tlog(f"{ds} K1 done")


if __name__ == "__main__":
    main()
