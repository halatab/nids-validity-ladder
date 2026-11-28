"""Stage J, parts J1+J2 (packet synthesis). VALIDATION ONLY. Prefix impJ_ (2017) / c18_j_ (2018).

Modifies nothing existing; frozen files + hashes untouched; deletes nothing. Reads only the
validation attack split + the already-saved hardened-model attack arrays.

J1  Take the repaired, rule-valid simulated attack flows against the HARDENED models:
      H0 = relaxed hill-climb vs hardened fusion  (impF_main_fusion_H0 / c18_f_main_fusion_H0)
      H2 = differential-evolution vs hardened fusion (impF_main_fusion_H2 / c18_f_main_fusion_H2)
    Re-repair (no-op confirm) + assert rule-valid. Stratify by attack type, <=1,500 flows/type
    (all types, seed 42). The flow universe is the 3,0xx attacked rows (that is what exists).
J2  For each flow synthesise a TCP packet sequence (Scapy) realising its features as closely as
    possible: per-direction packet counts + payload sizes + init windows, duration/IAT spacing,
    dst port, basic TCP flags. One pcap per (attacker, attack-type); each flow a unique src port.
    Save pcaps + a manifest (src_port -> orig row) + the selected simulated feature arrays +
    a realisability report (which features are exact / approximate / not realisable).
Modes: smoke | run. Reports free disk. J3-J6 are deferred until an extractor is chosen.
"""
import sys, os, json, time, hashlib, shutil, warnings
from datetime import datetime
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pylibs"))
from scapy.all import Ether, IP, TCP, Raw, wrpcap

warnings.filterwarnings("ignore")
import impV_validity as V

SEED = 42
PER_TYPE = 1500
CLIENT_IP = "10.8.0.2"; SERVER_IP = "10.8.0.1"
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:7.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def distribute(total, n):
    """Split a non-negative total into n integer parts summing to round(total); near-equal."""
    if n <= 0:
        return []
    total = max(0, int(round(total)))
    base, rem = divmod(total, n)
    return [min(65535, base + (1 if i < rem else 0)) for i in range(n)]


def synth_flow(row, idx, flow_id, t0, caps):
    g = lambda c: float(row[idx[c]])
    n_f = max(1, int(round(g("Total Fwd Packets"))))
    n_b = max(0, int(round(g("Total Backward Packets"))))
    if n_f + n_b > caps["max_pkts"]:
        caps["hits"] += 1
        scale = caps["max_pkts"] / (n_f + n_b)
        n_f = max(1, int(n_f * scale)); n_b = int(n_b * scale)
    L_f = max(0.0, g("Total Length of Fwd Packets"))
    L_b = max(0.0, g("Total Length of Bwd Packets"))
    dur = max(0.0, g("Flow Duration")) / 1e6
    win_f = int(np.clip(g("Init_Win_bytes_forward"), 0, 65535))
    win_b = int(np.clip(g("Init_Win_bytes_backward"), 0, 65535))
    dport = int(np.clip(g("Destination Port"), 0, 65535))
    sport = 1024 + (flow_id % 64000)
    fwd_iat = max(0.0, g("Fwd IAT Mean")) / 1e6
    bwd_iat = max(0.0, g("Bwd IAT Mean")) / 1e6
    fwd_sizes = distribute(L_f, n_f)
    bwd_sizes = distribute(L_b, n_b)

    # (time, dir) schedule; fwd by Fwd IAT Mean, bwd by Bwd IAT Mean offset half an IAT
    ft = [i * fwd_iat for i in range(n_f)]
    bt = [(0.5 * fwd_iat) + j * bwd_iat for j in range(n_b)]
    span = max(ft + bt) if (ft or bt) else 0.0
    if span > 0 and dur > 0:                       # stretch last packet so total span == duration
        shift = dur - span
        if shift > 0:
            if bt and (not ft or bt[-1] >= ft[-1]):
                bt[-1] += shift
            else:
                ft[-1] += shift
        elif span > dur:                           # too long: scale down uniformly
            sc = dur / span
            ft = [t * sc for t in ft]; bt = [t * sc for t in bt]

    events = ([(t, "f", fwd_sizes[i]) for i, t in enumerate(ft)] +
              [(t, "b", bwd_sizes[j]) for j, t in enumerate(bt)])
    events.sort(key=lambda e: e[0])
    pkts = []
    seen_f = seen_b = 0
    seq_f = 1000; seq_b = 5000
    for t, d, sz in events:
        if d == "f":
            first = (seen_f == 0); last = (seen_f == n_f - 1); seen_f += 1
            flags = "S" if first else ("FA" if last else ("PA" if sz > 0 else "A"))
            win = win_f if first else 8192
            p = (Ether() / IP(src=CLIENT_IP, dst=SERVER_IP) /
                 TCP(sport=sport, dport=dport, flags=flags, window=win, seq=seq_f))
            seq_f += max(1, sz)
        else:
            first = (seen_b == 0); last = (seen_b == n_b - 1); seen_b += 1
            flags = "SA" if first else ("FA" if last else ("PA" if sz > 0 else "A"))
            win = win_b if first else 8192
            p = (Ether() / IP(src=SERVER_IP, dst=CLIENT_IP) /
                 TCP(sport=dport, dport=sport, flags=flags, window=win, seq=seq_b))
            seq_b += max(1, sz)
        if sz > 0:
            p = p / Raw(b"\x00" * int(sz))
        p.time = t0 + t
        pkts.append(p)
    return pkts, sport, dport, n_f, n_b


REALISABILITY = {
    "realised_exact": [
        "Total Fwd Packets", "Total Backward Packets", "Destination Port",
        "Init_Win_bytes_forward", "Init_Win_bytes_backward",
        "Total Length of Fwd/Bwd Packets (sum of synthesised payloads)",
        "Fwd/Bwd Packet Length Mean (= total/count by construction)",
        "Subflow Fwd/Bwd Packets & Bytes (single subflow = totals)"],
    "realised_approx": [
        "Flow Duration (span forced to match; interior spacing approximate)",
        "Flow/Fwd/Bwd IAT Mean (packets spaced at the mean; Std/Max/Min not matched)",
        "Packet Length Max/Min/Std/Variance (payloads near-equal, so spread understated)",
        "Fwd/Bwd Header Length (fixed 20-byte TCP header, no options)",
        "SYN/FIN/PSH/ACK flag counts (set by handshake/data/teardown pattern, not matched to source)",
        "Flow Bytes/s, Flow/Fwd/Bwd Packets/s, Average/Avg Segment Size, Down/Up Ratio (derived)"],
    "not_realisable": [
        "RST/URG/CWE/ECE flag counts & Fwd/Bwd PSH/URG Flags (not emitted)",
        "min_seg_size_forward (depends on TCP option layout we do not vary)",
        "Active/Idle Mean/Std/Max/Min (no activity-gap model)",
        "Fwd/Bwd Avg Bytes/Bulk, Packets/Bulk, Bulk Rate (no bulk model)",
        "act_data_pkt_fwd (follows from payload placement, not controlled)"],
    "notes": "CIC time fields are microseconds; converted to seconds for pcap timestamps. "
             "Payload sizes are whole bytes; packets capped per flow only if over max_pkts."}


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
    mode = sys.argv[2] if len(sys.argv) > 2 else "run"
    smoke = (mode == "smoke")
    if ds == "2017":
        from imp_common import feature_columns, read_split_meta, read_split, OUT_DIR
        OUT = OUT_DIR; pre = "impJ"
        FILES = {"H0": "impF_main_fusion_H0_hillclimb_q200.npy",
                 "H2": "impF_main_fusion_H2_de_q200.npy"}
    else:
        import c18_common as C
        feature_columns = C.feature_columns; read_split_meta = C.read_split_meta; read_split = C.read_split
        OUT = C.OUT_DIR; pre = "c18_j"
        FILES = {"H0": "c18_f_main_fusion_H0_hillclimb_q200.npy",
                 "H2": "c18_f_main_fusion_H2_de_q200.npy"}
    per_type = 20 if smoke else PER_TYPE
    caps = {"max_pkts": 20000, "hits": 0}

    total0, used0, free0 = shutil.disk_usage("C:/")
    tlog(f"{ds}: free disk {free0/1e9:.2f} GB")

    cols = feature_columns(); idx = {c: i for i, c in enumerate(cols)}
    for need in ("Total Fwd Packets", "Total Backward Packets", "Flow Duration", "Destination Port"):
        assert need in idx, need

    meta = read_split_meta("fusion_val_attack")
    def stratified(meta, n_total, seed):
        counts = meta["Label"].value_counts(); n = len(meta); parts = []
        for lab, c in counts.items():
            k = min(int(c), max(5, round(n_total * c / n)))
            parts.append(meta[meta["Label"] == lab].sample(n=k, random_state=seed))
        return set(pd.concat(parts)["row_id"])
    ids = stratified(meta, 3000, SEED)
    keep = meta["row_id"].isin(ids).to_numpy()
    km = meta[keep].reset_index(drop=True)
    order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    labels = km.iloc[order]["Label"].to_numpy()
    nrows = int(keep.sum())
    tlog(f"{ds}: flow universe {nrows} attacked rows; types {sorted(set(labels))}")

    # pcap output dir (project results dir; fall back to temp directory on CFA block)
    pdir = OUT / f"{pre}_pcaps"
    try:
        os.makedirs(pdir, exist_ok=True)
        tp = pdir / ".w"; tp.write_text("x"); tp.unlink()
    except Exception:
        pdir = os.path.join(os.path.dirname(__file__), f"{pre}_pcaps"); os.makedirs(pdir, exist_ok=True)
        pdir = __import__("pathlib").Path(pdir)
        tlog(f"{ds}: project dir not writable -> pcaps to temp directory {pdir}")

    manifest = []; pcap_info = []; sim_rows = {"H0": [], "H2": []}
    for atk, fname in FILES.items():
        arr = np.load(OUT / fname)
        assert arr.shape[0] == nrows, f"{fname} rows {arr.shape[0]} != {nrows}"
        arr = V.R.repair_np(arr.copy(), idx)                     # re-repair (confirm rule-valid)
        rv = float((np.abs(V.R.repair_np(arr.copy(), idx) - arr) > 1e-6).any(1).mean())
        tlog(f"{ds} {atk}: loaded {fname} {arr.shape}; repair-idempotent changed-frac {rv:.4f}")
        flow_id = 0
        for lab in pd.unique(labels):
            sel = np.where(labels == lab)[0]
            rng = np.random.default_rng(SEED)
            if len(sel) > per_type:
                sel = np.sort(rng.choice(sel, size=per_type, replace=False))
            safe = str(lab).replace(" ", "").replace("/", "-").replace("--", "-")
            pkts_all = []
            t0 = 1_000_000_000.0
            for r in sel:
                pkts, sport, dport, n_f, n_b = synth_flow(arr[r], idx, flow_id, t0, caps)
                manifest.append({"dataset": ds, "attacker": atk, "label": lab, "orig_row": int(r),
                                 "src_port": sport, "dst_port": dport, "n_fwd": n_f, "n_bwd": n_b,
                                 "n_pkts": len(pkts), "pcap": f"{pre}_{atk}_{safe}.pcap"})
                sim_rows[atk].append(arr[r])
                pkts_all.extend(pkts)
                t0 += 100.0                                     # separate flows in time
                flow_id += 1
            if pkts_all:
                pth = pdir / f"{pre}_{atk}_{safe}.pcap"
                wrpcap(str(pth), pkts_all)
                pcap_info.append({"pcap": pth.name, "attacker": atk, "label": lab,
                                  "flows": int(len(sel)), "packets": len(pkts_all),
                                  "bytes": int(os.path.getsize(pth))})
                tlog(f"  wrote {pth.name}: {len(sel)} flows, {len(pkts_all)} pkts, {os.path.getsize(pth)/1e3:.0f} KB")

    mdf = pd.DataFrame(manifest)
    mdf.to_parquet(OUT / f"{pre}_manifest.parquet", index=False)
    for atk in FILES:
        np.save(OUT / f"{pre}_sim_{atk}.npy", np.array(sim_rows[atk], dtype="float64"))

    total, used, free = shutil.disk_usage("C:/")
    report = {
        "dataset": ds, "mode": mode, "seed": SEED, "per_type_cap": per_type,
        "flow_universe_rows": nrows, "attackers": list(FILES), "source_arrays": FILES,
        "flows_synthesised": {atk: int((mdf["attacker"] == atk).sum()) for atk in FILES},
        "per_type_counts": {atk: mdf[mdf["attacker"] == atk]["label"].value_counts().to_dict()
                            for atk in FILES},
        "pcaps": pcap_info, "pcap_dir": str(pdir),
        "total_packets": int(mdf["n_pkts"].sum()),
        "total_pcap_bytes": int(sum(p["bytes"] for p in pcap_info)),
        "packet_cap_hits": caps["hits"], "max_pkts_per_flow": caps["max_pkts"],
        "realisability": REALISABILITY,
        "manifest": f"{pre}_manifest.parquet",
        "sim_feature_arrays": {atk: f"{pre}_sim_{atk}.npy" for atk in FILES},
        "J3_J6_status": "deferred: awaiting CICFlowMeter extractor choice",
        "free_disk_GB": round(free / 1e9, 2)}
    (OUT / f"{pre}_build_summary.txt").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n=== {ds} Stage J1+J2 ===")
    print("flows:", report["flows_synthesised"], "| packets:", report["total_packets"],
          "| pcap MB:", round(report["total_pcap_bytes"] / 1e6, 2), "| cap hits:", caps["hits"])
    print("pcap dir:", pdir, "| free disk GB:", report["free_disk_GB"])
    tlog(f"{ds} J1+J2 done")


if __name__ == "__main__":
    main()
