"""Stage J, parts J3-J6 with the pip Python cicflowmeter. VALIDATION ONLY.

CAVEAT (stated up front): this extractor is NOT the Java CICFlowMeter-V3 that generated
CIC-IDS2017/2018. It is a third-party Python reimplementation (pip `cicflowmeter`), so any
feature gap mixes TWO effects: (1) our pcap synthesis not realising a feature, and (2) the
extractor computing it differently from the dataset's tool. The ORIGINAL-flow control (J-spec
req 1) isolates effect (2): a feature that already diverges on unmodified real flows is an
extractor/synthesis artefact, not an evasion-flow property.

J3  Extract features from every pcap (evasion H0, evasion H2, and control = ORIGINAL unmodified
    attack flows) with pip cicflowmeter (rdpcap -> FlowSession, no tcpdump). Map its 82 columns
    to the dataset's 77 (time fields x1e6: cfm emits seconds, dataset uses microseconds).
J4  Per-feature relative error, Pearson correlation, within-tolerance share, for three groups:
      (a) detector features = timing-tree (S2) union functional-tree (S3) inputs  [NB KitNET
          consumes ALL 77, reported as the full-table/"all" row],
      (b) attacker-modified = windows, byte totals, packet counts, IATs (spec list),
      (c) all remaining. Tolerance stated below.
J5  Detection on EXTRACTED vs SIMULATED features for frozen KitNET, timing tree, hardened tree,
    fusion; for evasion flows and control flows; how many evasion flows stay evasive.
J6  Plain answer. Reports free disk; stops if < 3 GB.
Modes: smoke | run.
"""
import os, sys, json, time, shutil, warnings
from datetime import datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "pylibs")); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import impV_validity as V
from run_cfm import extract as cfm_extract
from stageJ_build import synth_flow, distribute          # reuse the J2 synthesiser

TOL = 0.10          # within-tolerance = |ext-sim| <= TOL*|sim| + ABS_FLOOR
ABS_FLOOR = 1.0
SEED = 42
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:7.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

# dataset feature -> (cfm column, time-scale)
TIME = 1e6
MAP = {
 'Destination Port':('dst_port',1),'Flow Duration':('flow_duration',TIME),
 'Total Fwd Packets':('tot_fwd_pkts',1),'Total Backward Packets':('tot_bwd_pkts',1),
 'Total Length of Fwd Packets':('totlen_fwd_pkts',1),'Total Length of Bwd Packets':('totlen_bwd_pkts',1),
 'Fwd Packet Length Max':('fwd_pkt_len_max',1),'Fwd Packet Length Min':('fwd_pkt_len_min',1),
 'Fwd Packet Length Mean':('fwd_pkt_len_mean',1),'Fwd Packet Length Std':('fwd_pkt_len_std',1),
 'Bwd Packet Length Max':('bwd_pkt_len_max',1),'Bwd Packet Length Min':('bwd_pkt_len_min',1),
 'Bwd Packet Length Mean':('bwd_pkt_len_mean',1),'Bwd Packet Length Std':('bwd_pkt_len_std',1),
 'Flow Bytes/s':('flow_byts_s',1),'Flow Packets/s':('flow_pkts_s',1),
 'Flow IAT Mean':('flow_iat_mean',TIME),'Flow IAT Std':('flow_iat_std',TIME),
 'Flow IAT Max':('flow_iat_max',TIME),'Flow IAT Min':('flow_iat_min',TIME),
 'Fwd IAT Total':('fwd_iat_tot',TIME),'Fwd IAT Mean':('fwd_iat_mean',TIME),'Fwd IAT Std':('fwd_iat_std',TIME),
 'Fwd IAT Max':('fwd_iat_max',TIME),'Fwd IAT Min':('fwd_iat_min',TIME),
 'Bwd IAT Total':('bwd_iat_tot',TIME),'Bwd IAT Mean':('bwd_iat_mean',TIME),'Bwd IAT Std':('bwd_iat_std',TIME),
 'Bwd IAT Max':('bwd_iat_max',TIME),'Bwd IAT Min':('bwd_iat_min',TIME),
 'Fwd PSH Flags':('fwd_psh_flags',1),'Bwd PSH Flags':('bwd_psh_flags',1),
 'Fwd URG Flags':('fwd_urg_flags',1),'Bwd URG Flags':('bwd_urg_flags',1),
 'Fwd Header Length':('fwd_header_len',1),'Bwd Header Length':('bwd_header_len',1),
 'Fwd Packets/s':('fwd_pkts_s',1),'Bwd Packets/s':('bwd_pkts_s',1),
 'Min Packet Length':('pkt_len_min',1),'Max Packet Length':('pkt_len_max',1),
 'Packet Length Mean':('pkt_len_mean',1),'Packet Length Std':('pkt_len_std',1),'Packet Length Variance':('pkt_len_var',1),
 'FIN Flag Count':('fin_flag_cnt',1),'SYN Flag Count':('syn_flag_cnt',1),'RST Flag Count':('rst_flag_cnt',1),
 'PSH Flag Count':('psh_flag_cnt',1),'ACK Flag Count':('ack_flag_cnt',1),'URG Flag Count':('urg_flag_cnt',1),
 'CWE Flag Count':('cwr_flag_count',1),'ECE Flag Count':('ece_flag_cnt',1),
 'Down/Up Ratio':('down_up_ratio',1),'Average Packet Size':('pkt_size_avg',1),
 'Avg Fwd Segment Size':('fwd_seg_size_avg',1),'Avg Bwd Segment Size':('bwd_seg_size_avg',1),
 'Fwd Avg Bytes/Bulk':('fwd_byts_b_avg',1),'Fwd Avg Packets/Bulk':('fwd_pkts_b_avg',1),'Fwd Avg Bulk Rate':('fwd_blk_rate_avg',1),
 'Bwd Avg Bytes/Bulk':('bwd_byts_b_avg',1),'Bwd Avg Packets/Bulk':('bwd_pkts_b_avg',1),'Bwd Avg Bulk Rate':('bwd_blk_rate_avg',1),
 'Subflow Fwd Packets':('subflow_fwd_pkts',1),'Subflow Fwd Bytes':('subflow_fwd_byts',1),
 'Subflow Bwd Packets':('subflow_bwd_pkts',1),'Subflow Bwd Bytes':('subflow_bwd_byts',1),
 'Init_Win_bytes_forward':('init_fwd_win_byts',1),'Init_Win_bytes_backward':('init_bwd_win_byts',1),
 'act_data_pkt_fwd':('fwd_act_data_pkts',1),'min_seg_size_forward':('fwd_seg_size_min',1),
 'Active Mean':('active_mean',1),'Active Std':('active_std',1),'Active Max':('active_max',1),'Active Min':('active_min',1),
 'Idle Mean':('idle_mean',1),'Idle Std':('idle_std',1),'Idle Max':('idle_max',1),'Idle Min':('idle_min',1),
}
ATTACKER_MOD = [  # group (b): windows, byte totals, packet counts, IATs
 'Init_Win_bytes_forward','Init_Win_bytes_backward','Total Length of Fwd Packets','Total Length of Bwd Packets',
 'Subflow Fwd Bytes','Subflow Bwd Bytes','Total Fwd Packets','Total Backward Packets',
 'Subflow Fwd Packets','Subflow Bwd Packets','Flow IAT Mean','Flow IAT Std','Flow IAT Max','Flow IAT Min',
 'Fwd IAT Total','Fwd IAT Mean','Fwd IAT Std','Fwd IAT Max','Fwd IAT Min',
 'Bwd IAT Total','Bwd IAT Mean','Bwd IAT Std','Bwd IAT Max','Bwd IAT Min']


def extracted_matrix(pcap, manifest_rows, cols, cfm_dir):
    """Run cfm on one pcap, align rows to manifest (by src_port), return (ext 77-matrix, orig_rows, nsplit)."""
    out = os.path.join(cfm_dir, os.path.basename(pcap)[:-5] + ".csv")
    cfm_extract(pcap, out)
    if not os.path.exists(out):
        return None, None, 0
    d = pd.read_csv(out)
    if len(d) == 0:
        return None, None, 0
    d["np"] = d["tot_fwd_pkts"].fillna(0) + d["tot_bwd_pkts"].fillna(0)
    nsplit = int((d.groupby("src_port").size() > 1).sum())
    d = d.sort_values("np").drop_duplicates("src_port", keep="last").set_index("src_port")
    rows = []; orig = []
    for _, mr in manifest_rows.iterrows():
        sp = mr["src_port"]
        if sp not in d.index:
            continue
        e = d.loc[sp]
        vec = np.full(len(cols), 0.0)
        for j, c in enumerate(cols):
            cfmc, sc = MAP[c]
            v = e.get(cfmc, 0.0)
            vec[j] = (float(v) * sc) if pd.notna(v) else 0.0
        rows.append(vec); orig.append(int(mr["orig_row"]))
    if not rows:
        return None, None, nsplit
    return np.array(rows), np.array(orig), nsplit


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
    mode = sys.argv[2] if len(sys.argv) > 2 else "run"
    smoke = (mode == "smoke")
    free0 = shutil.disk_usage("C:/").free / 1e9
    tlog(f"{ds}: free disk {free0:.2f} GB")
    if free0 < 3.0:
        print("ABORT: free disk < 3 GB"); return

    if ds == "2017":
        import imp_common as CM
        from imp_common import OUT_DIR
        import impR_relaxed as R, impD_adversarial_loop as D
        OUT = OUT_DIR; pre = "impJ"
        cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        det = R.Detectors(cols, I)
        s2 = __import__("joblib").load(OUT / "impD_round2_s2.joblib")
        blob = __import__("joblib").load(OUT / "impF_fusion.joblib")
        s3 = __import__("joblib").load(OUT / "impF_s3.joblib")
        fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"]); fuse = D.fused_score
    else:
        import c18_common as C, c18_c2 as C2
        import joblib
        OUT = C.OUT_DIR; pre = "c18_j"
        cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        det = C.C18Detectors(cols, I)
        s2 = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2; det.s2i = [I[c] for c in s2.feature_names_in_]
        blob = joblib.load(OUT / "c18_f_fusion.joblib")
        s3 = joblib.load(OUT / "c18_f_s3.joblib")
        fusion = blob["fusion"]; s3_thr = float(blob["s3_threshold"]); fuse = C2.fused_score

    import joblib
    s2i = [I[c] for c in s2.feature_names_in_]; s3i = [I[c] for c in s3.feature_names_in_]
    thr_kit = float(getattr(det, "thr_kit", 0.99))   # KitNET percentile @~1% FPR (2017 calibrated; 2018 default)
    fus_thr = float(fusion["threshold"])

    # feature groups
    detector_feats = sorted(set(list(s2.feature_names_in_)) | set(list(s3.feature_names_in_)))
    a = [c for c in cols if c in detector_feats]
    b = [c for c in cols if c in ATTACKER_MOD]
    ab = set(a) | set(b)
    c_rest = [c for c in cols if c not in ab]
    tlog(f"{ds}: group a(detector trees) {len(a)} | b(attacker-mod) {len(b)} | c(rest) {len(c_rest)} | a-and-b {len(set(a)&set(b))}")

    manifest = pd.read_parquet(OUT / f"{pre}_manifest.parquet")
    sim = {atk: np.load(OUT / f"{pre}_sim_{atk}.npy") for atk in ("H0", "H2")}

    # ---- control: ORIGINAL unmodified attack flows (same stratified rows) ----
    meta = CM_read_meta(ds)
    base, labels, orig_ids = build_base(ds, cols)
    cpdir = OUT / f"{pre}_ctrl_pcaps"
    try:
        os.makedirs(cpdir, exist_ok=True)
    except Exception:
        cpdir = __import__("pathlib").Path(HERE) / f"{pre}_ctrl_pcaps"; os.makedirs(cpdir, exist_ok=True)
    cfm_dir = os.path.join(HERE, "cfm_out"); os.makedirs(cfm_dir, exist_ok=True)

    # build control pcaps + manifest (one pcap per type) from the original features
    from scapy.all import wrpcap
    ctrl_manifest = []
    uniq_types = list(pd.unique(labels))
    if smoke:
        uniq_types = uniq_types[:3]
    caps = {"max_pkts": 20000, "hits": 0}
    for lab in uniq_types:
        sel = np.where(labels == lab)[0]
        if smoke:
            sel = sel[:20]
        safe = str(lab).replace(" ", "").replace("/", "-")
        pkts_all = []; t0 = 1_000_000_000.0; fid = 0
        pth = cpdir / f"{pre}_ctrl_{safe}.pcap"
        for r in sel:
            pk, sp, dp, nf, nb = synth_flow(base[r], I, fid, t0, caps)
            ctrl_manifest.append({"label": lab, "orig_row": int(r), "src_port": sp, "pcap": pth.name})
            pkts_all.extend(pk); t0 += 100.0; fid += 1
        if pkts_all:
            wrpcap(str(pth), pkts_all)
    cmani = pd.DataFrame(ctrl_manifest)
    sim_ctrl = base[cmani["orig_row"].to_numpy()] if len(cmani) else np.empty((0, len(cols)))
    tlog(f"{ds}: control pcaps built ({len(cmani)} flows)")

    # ---- J3 extract + align all three groups ----
    def collect(mani, src_pre, sim_full_by_orig):
        ext_list, sim_list, nsplit = [], [], 0
        pdir = (OUT / f"{pre}_pcaps") if src_pre == "ev" else cpdir
        for pcap_name, grp in mani.groupby("pcap"):
            pth = str(pdir / pcap_name)
            if not os.path.exists(pth):
                continue
            em, orig, ns = extracted_matrix(pth, grp, cols, cfm_dir)
            nsplit += ns
            if em is None:
                continue
            ext_list.append(em)
            sim_list.append(sim_full_by_orig(orig))
        if not ext_list:
            return None, None, nsplit
        return np.vstack(ext_list), np.vstack(sim_list), nsplit

    groups = {}
    for atk in ("H0", "H2"):
        m = manifest[manifest["attacker"] == atk]
        if smoke:
            m = m.groupby("label").head(20)
        sim_by_orig = {int(o): sim[atk][k] for k, o in enumerate(
            manifest[manifest["attacker"] == atk]["orig_row"].to_numpy())}
        ext, sm, nsp = collect(m, "ev", lambda orig, d=sim_by_orig: np.array([d[o] for o in orig]))
        groups[atk] = (sm, ext, nsp)
        tlog(f"{ds} {atk}: aligned {0 if ext is None else len(ext)} flows (splits {nsp})")
    sim_ctrl_by_orig = {int(o): sim_ctrl[k] for k, o in enumerate(cmani["orig_row"].to_numpy())}
    ext, sm, nsp = collect(cmani, "ctrl", lambda orig, d=sim_ctrl_by_orig: np.array([d[o] for o in orig]))
    groups["control"] = (sm, ext, nsp)
    tlog(f"{ds} control: aligned {0 if ext is None else len(ext)} flows (splits {nsp})")

    # ---- J4 per-feature metrics + group aggregates ----
    def feat_metrics(simM, extM):
        rows = []
        for j, c in enumerate(cols):
            s = simM[:, j].astype(float); e = extM[:, j].astype(float)
            denom = np.abs(s) + ABS_FLOOR
            relerr = np.abs(e - s) / denom
            within = (np.abs(e - s) <= TOL * np.abs(s) + ABS_FLOOR)
            corr = float(np.corrcoef(s, e)[0, 1]) if (s.std() > 1e-9 and e.std() > 1e-9) else float("nan")
            rows.append({"feature": c, "rel_err_median": float(np.median(relerr)),
                         "rel_err_mean": float(np.mean(relerr)), "corr": corr,
                         "within_tol_share": float(within.mean())})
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
    for g, (simM, extM, nsp) in groups.items():
        if extM is None:
            j4[g] = {"error": "no aligned flows"}; continue
        fm = feat_metrics(simM, extM)
        feat_tables[g] = fm
        j4[g] = {"n_flows": int(len(extM)), "groups": group_agg(fm)}

    # ---- J5 detection sim vs ext ----
    def detect(M):
        M = M.astype("float64")
        s1 = det.percentile(det.kitnet(M))
        p2 = s2.predict_proba(M[:, s2i])[:, 1]
        p3 = s3.predict_proba(M[:, s3i])[:, 1]
        fs = fuse(fusion, s1, p2, p3)
        return {"kitnet": s1 > thr_kit, "timing_tree": p2 > 0.5,
                "hardened_tree": p3 > s3_thr, "fusion": fs > fus_thr}, fs

    j5 = {}
    for g, (simM, extM, nsp) in groups.items():
        if extM is None:
            j5[g] = {"error": "no aligned flows"}; continue
        ds_sim, _ = detect(simM); ds_ext, _ = detect(extM)
        rec = {"n_flows": int(len(extM))}
        for k in ("kitnet", "timing_tree", "hardened_tree", "fusion"):
            sd = ds_sim[k]; ed = ds_ext[k]
            rec[k] = {"sim_detect_rate": round(float(sd.mean()), 4),
                      "ext_detect_rate": round(float(ed.mean()), 4),
                      "agree_share": round(float((sd == ed).mean()), 4)}
        # evasion accounting on the fusion (evasive = NOT detected)
        sim_evasive = ~ds_sim["fusion"]; ext_evasive = ~ds_ext["fusion"]
        n_ev = int(sim_evasive.sum())
        rec["fusion_evasion"] = {
            "sim_evasive_flows": n_ev,
            "stay_evasive_after_extract": int((sim_evasive & ext_evasive).sum()),
            "become_detected_after_extract": int((sim_evasive & ~ext_evasive).sum()),
            "stay_evasive_frac": round(float((sim_evasive & ext_evasive).sum() / n_ev), 4) if n_ev else None}
        j5[g] = rec

    # ---- save full per-feature tables ----
    for g, fm in feat_tables.items():
        fm.to_csv(OUT / f"{pre}_J4_featurewise_{g}.csv", index=False)

    free = shutil.disk_usage("C:/").free / 1e9
    report = {
        "dataset": ds, "mode": mode, "extractor": "pip cicflowmeter (Python reimplementation)",
        "EXTRACTOR_CAVEAT": "NOT the Java CICFlowMeter-V3 that generated the dataset; feature gaps "
                            "mix synthesis error AND extractor-implementation difference. The control "
                            "(original unmodified flows) isolates the extractor/synthesis artefact.",
        "tolerance": {"within_tol_rule": "|ext-sim| <= 0.10*|sim| + 1.0", "rel_tol": TOL, "abs_floor": ABS_FLOOR},
        "time_unit_fix": "cfm time fields (duration, all IAT) multiplied by 1e6 (cfm seconds -> dataset microseconds)",
        "feature_groups": {"a_detector_trees (S2 timing + S3 functional)": a,
                           "b_attacker_modified (windows/bytes/packets/IATs)": b,
                           "c_remaining": c_rest,
                           "NOTE_kitnet": "KitNET consumes ALL 77 features (net.execute on full row); "
                                          "its extractor sensitivity is the 'all77' row + J5 KitNET detection."},
        "flows_aligned": {g: (0 if v[1] is None else int(len(v[1]))) for g, v in groups.items()},
        "flow_splits_by_cfm": {g: int(v[2]) for g, v in groups.items()},
        "J4_per_feature_grouped": j4,
        "J5_detection_sim_vs_ext": j5,
        "per_feature_tables": {g: f"{pre}_J4_featurewise_{g}.csv" for g in feat_tables},
        "free_disk_GB": round(free, 2)}
    (OUT / f"{pre}_J3J6_summary.txt").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n=== {ds} Stage J3-J6 ({report['extractor']}) ===")
    print(json.dumps({"flows": report["flows_aligned"], "J4": {g: j4[g].get("groups") for g in j4},
                      "J5": {g: j5[g].get("fusion_evasion") for g in j5}}, indent=2, default=str))
    print("free disk GB:", round(free, 2))
    tlog(f"{ds} J3-J6 done")


# ---- helpers that need the dataset's own common module ----
def CM_read_meta(ds):
    if ds == "2017":
        from imp_common import read_split_meta
    else:
        from c18_common import read_split_meta
    return read_split_meta("fusion_val_attack")


def build_base(ds, cols):
    if ds == "2017":
        from imp_common import read_split_meta, read_split
    else:
        from c18_common import read_split_meta, read_split
    meta = read_split_meta("fusion_val_attack")
    counts = meta["Label"].value_counts(); n = len(meta); parts = []
    for lab, cnt in counts.items():
        k = min(int(cnt), max(5, round(3000 * cnt / n)))
        parts.append(meta[meta["Label"] == lab].sample(n=k, random_state=SEED))
    ids = set(pd.concat(parts)["row_id"])
    keep = meta["row_id"].isin(ids).to_numpy()
    km = meta[keep].reset_index(drop=True)
    order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    base = read_split("fusion_val_attack", cols).to_numpy("float64")[keep][order]
    labels = km.iloc[order]["Label"].to_numpy()
    return base, labels, km.iloc[order]["row_id"].to_numpy()


if __name__ == "__main__":
    main()
