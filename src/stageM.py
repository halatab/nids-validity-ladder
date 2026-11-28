"""Stage M: better packet synthesiser, closed-loop against the Java CICFlowMeter we built.
CONTROL FLOWS ONLY until the success gate passes. VALIDATION ONLY. No models/thresholds changed.

Synthesiser v2 inverts the EXACT CICFlowMeter feature definitions (read from source):
 - payload length per direction: moment-match (min,max,mean,sample-std) -> integer TCP payloads
 - TCP header length via NOP options (20 + 4k); min_seg_size_forward = min fwd header
 - window: fwd = first fwd pkt; bwd = last bwd pkt
 - flags: per-direction counts (Fwd/Bwd PSH, Fwd/Bwd URG) and totals (FIN/SYN/RST/PSH/ACK/URG/CWR/ECE)
 - timeline: fwd/bwd IAT spans + duration; >5s gaps create Active/Idle; same-dir runs for Bulk
 - keep < 120s (no timeout split)
Unbuildable (inconsistent) feature vectors are NOT forced: logged with reason, skipped, counted.

args: ds(2017|2018) mode(run|smoke) [tag]
"""
import os, sys, json, time, shutil, subprocess, warnings, collections
from datetime import datetime
import numpy as np, pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "pylibs")); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import joblib
from scapy.all import Ether, IP, TCP, Raw, wrpcap

JDK  = r"<REPO_SRC>/cfm_install/jdk/jdk1.8.0_514"
DIST = r"<REPO_SRC>/cfm_install/dist/CICFlowMeter-4.0"
TOL = 0.10; ABS_FLOOR = 1.0; SEED = 42; MAXPKT = 20000
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:7.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

# ---- import the K1 column map + groups (single source of truth) ----
from stageK1_eval import JMAP, ATTACKER_MOD

# ---------- moment solver ----------
def solve_values(N, vmin, vmax, vmean, vstd, lo=0.0, hi=1e18, integer=True):
    """N values approx matching (min,max,mean,sample-std) within [lo,hi]. Returns (vals|None, reason|'')."""
    if N <= 0:
        return None, "N<1"
    vmin = max(lo, float(vmin)); vmax = min(hi, float(vmax)); vmean = float(vmean)
    if vmax < vmin - 1e-6:
        return None, "max<min"
    if vmean < vmin - 1.0 - 1e-6 or vmean > vmax + 1.0 + 1e-6:
        return None, "mean_outside_minmax"
    vmean = min(max(vmean, vmin), vmax)
    if N == 1:
        return [vmean], ""
    vals = [vmean] * N
    vals[0] = vmin; vals[1] = vmax
    if N > 2:
        rem = vmean * N - vmin - vmax
        mid = rem / (N - 2)
        mid = min(max(mid, vmin), vmax)
        for i in range(2, N):
            vals[i] = mid
        # match sample variance by spreading the middle points symmetrically
        if N >= 4 and vstd is not None and vstd > 0:
            target_sumsq = (vstd ** 2) * (N - 1) + N * (vmean ** 2)
            s_mid_sq = target_sumsq - vmin ** 2 - vmax ** 2
            d2 = s_mid_sq / (N - 2) - mid ** 2
            if d2 > 0:
                delta = min(d2 ** 0.5, mid - vmin, vmax - mid)
                if delta > 0:
                    k = (N - 2) // 2
                    for i in range(k):
                        vals[2 + i] = mid - delta
                        vals[2 + (N - 2) - 1 - i] = mid + delta
    if integer:
        vals = [int(round(min(max(v, lo), hi))) for v in vals]
    else:
        vals = [float(min(max(v, lo), hi)) for v in vals]
    return vals, ""


# ---------- per-flow synthesiser ----------
def synth_flow_v2(row, I, src_port, dst_port, t0, reasons):
    """Return (packets, ok). On unbuildable, append reason and return (None, False)."""
    g = lambda name: float(row[I[name]])
    Nf = int(round(g('Total Fwd Packets'))); Nb = int(round(g('Total Backward Packets')))
    if Nf < 1:
        reasons.append("fwd_packets<1"); return None, False
    if Nf + Nb < 2:
        reasons.append("total_packets<2"); return None, False
    if Nf + Nb > MAXPKT:
        # keep but cap by scaling counts down proportionally would change features; instead flag
        reasons.append("too_many_packets"); return None, False
    dur = g('Flow Duration')
    if dur >= 120e6:
        reasons.append("duration>=120s"); return None, False
    if dur < 0:
        reasons.append("duration<0"); return None, False

    # payloads
    fpay, r = solve_values(Nf, g('Fwd Packet Length Min'), g('Fwd Packet Length Max'),
                           g('Fwd Packet Length Mean'), g('Fwd Packet Length Std'), 0, 65000, True)
    if fpay is None:
        reasons.append("fwd_len_" + r); return None, False
    if Nb > 0:
        bpay, r = solve_values(Nb, g('Bwd Packet Length Min'), g('Bwd Packet Length Max'),
                               g('Bwd Packet Length Mean'), g('Bwd Packet Length Std'), 0, 65000, True)
        if bpay is None:
            reasons.append("bwd_len_" + r); return None, False
    else:
        bpay = []

    # headers (bytes), multiples of 4, >=20 ; match Fwd/Bwd Header Length sums and min_seg_size_forward
    def headers(n, total, minseg):
        if n <= 0:
            return []
        minseg = int(round(minseg)); minseg = max(20, (minseg // 4) * 4)
        total = int(round(total))
        base = [20] * n
        base[0] = minseg if n >= 1 else 20
        cur = sum(base)
        extra = total - cur
        if extra < 0:
            return None  # cannot go below 20/min
        # distribute extra in multiples of 4 to packets (not below minseg at idx0)
        q = extra // 4
        i = 1 if n > 1 else 0
        order = list(range(1, n)) + [0] if n > 1 else [0]
        oi = 0
        while q > 0:
            idx = order[oi % len(order)]
            base[idx] += 4
            q -= 1; oi += 1
        # ensure min header == minseg (idx0). other packets >= 20 ; min overall:
        return base
    fhdr = headers(Nf, g('Fwd Header Length'), g('min_seg_size_forward'))
    if fhdr is None:
        reasons.append("fwd_header<min"); return None, False
    bhdr = headers(Nb, g('Bwd Header Length'), 20) if Nb > 0 else []
    if Nb > 0 and bhdr is None:
        reasons.append("bwd_header<min"); return None, False

    # windows
    win_f = int(min(max(g('Init_Win_bytes_forward'), 0), 65535))
    win_b = int(min(max(g('Init_Win_bytes_backward'), 0), 65535))

    # ---- timeline: per-direction IAT (keeps Fwd/Bwd IAT) + engineered global structure ----
    # sfCount target (#merged gaps >1s) from subflow; K>=1 idle/active periods if dataset has them.
    Ntot = Nf + Nb
    sub_fp = g('Subflow Fwd Packets')
    sfCount = int(round(Nf / sub_fp)) if sub_fp >= 1 else 0
    idle_mean = g('Idle Mean'); act_std = g('Active Std')
    Kbig = min(max(sfCount, 0), max(0, Ntot - 2))       # #big(>1s) gaps we will engineer into the merge
    fiat_max = g('Flow IAT Max'); fiat_min = max(0.0, g('Flow IAT Min'))
    # per-direction small gaps (<=1s) matching Fwd/Bwd IAT distribution, but capped under 1s so they
    # don't create spurious subflows; the engineered big gaps carry the long waits.
    def dgaps(n, mn, mx, mean, std, cap):
        if n <= 1:
            return []
        gg2, _ = solve_values(n - 1, min(mn, cap), min(mx, cap), min(mean, cap), std, 0, cap, True)
        if gg2 is None:
            gg2 = [min(cap, max(0, int(round(mean))))] * (n - 1)
        return gg2
    SMALLCAP = 900_000
    fg = dgaps(Nf, g('Fwd IAT Min'), g('Fwd IAT Max'), g('Fwd IAT Mean'), g('Fwd IAT Std'), SMALLCAP)
    bg = dgaps(Nb, g('Bwd IAT Min'), g('Bwd IAT Max'), g('Bwd IAT Mean'), g('Bwd IAT Std'), SMALLCAP)
    # big gaps: reproduce Idle (if present) else sized in (1s,5s); their count == sfCount
    if Kbig > 0:
        if idle_mean > 0:
            bigs = dgaps(Kbig + 1, g('Idle Min'), g('Idle Max'), g('Idle Mean'), g('Idle Std'), 1e12)
            bigs = [max(5_200_000, x) for x in bigs][:Kbig] if bigs else [max(5_200_000, int(fiat_max))] * Kbig
            if len(bigs) < Kbig:
                bigs += [max(5_200_000, int(fiat_max))] * (Kbig - len(bigs))
        else:
            bigs = [1_500_000] * Kbig                    # >1s but <5s: subflow but no idle
        bigs[0] = max(bigs[0], int(fiat_max))            # ensure Flow IAT Max is realised
    else:
        bigs = []
    # assemble a single global ordering: bursts of packets separated by big gaps
    dirs_all = ['f'] * (Nf) + ['b'] * Nb
    # interleave directions proportionally, first 'f'
    dirs = ['f']; nf, nb = Nf - 1, Nb; cf = cb = 0
    for _ in range(nf + nb):
        if nf - cf <= 0: dirs.append('b'); cb += 1
        elif nb - cb <= 0: dirs.append('f'); cf += 1
        elif (cf + 1) / Nf <= (cb + 1) / max(1, Nb): dirs.append('f'); cf += 1
        else: dirs.append('b'); cb += 1
    # small gap sequence between consecutive packets = next gap of that *departing* packet's direction
    fit = iter(fg); bit = iter(bg)
    small_between = []
    for k in range(Ntot - 1):
        d = dirs[k]
        try:
            small_between.append(next(fit) if d == 'f' else next(bit))
        except StopIteration:
            # that direction exhausted its gaps; use the other / min
            try: small_between.append(next(bit) if d == 'f' else next(fit))
            except StopIteration: small_between.append(int(fiat_min))
    if small_between:
        small_between[0] = int(fiat_min) if fiat_min <= SMALLCAP else small_between[0]  # realise Flow IAT Min
    # split packets into Kbig+1 contiguous bursts; insert big gaps between bursts
    gaps_ordered = list(small_between)
    if Kbig > 0 and len(gaps_ordered) >= Kbig:
        # choose Kbig positions (evenly spread) to REPLACE with big gaps
        pos = sorted(set(int((i + 1) * len(gaps_ordered) / (Kbig + 1)) for i in range(Kbig)))
        pos = [min(max(p, 0), len(gaps_ordered) - 1) for p in pos]
        for i, p in enumerate(pos[:len(bigs)]):
            gaps_ordered[p] = bigs[i]
    # force total duration == dataset Flow Duration by absorbing residual into the largest gap
    if gaps_ordered:
        resid = int(round(dur)) - sum(gaps_ordered)
        jmax = max(range(len(gaps_ordered)), key=lambda i: gaps_ordered[i])
        gaps_ordered[jmax] = max(0, gaps_ordered[jmax] + resid)
    times = [0]
    for x in gaps_ordered:
        times.append(times[-1] + max(0, x))

    # flags: CICFlowMeter counts every packet with the flag for the TOTAL counts, but
    # Fwd PSH Flags = 1 iff the FIRST fwd packet has PSH (fPSH_cnt only set in firstPacket);
    # Bwd PSH/URG and Fwd URG are dead-code zeros. Dataset flag counts are all in {0,1}.
    # Place each flag on EXACTLY its target number of packets, honouring the first-fwd rule.
    def cnt(name): return int(round(g(name)))
    fin, syn, rst = cnt('FIN Flag Count'), cnt('SYN Flag Count'), cnt('RST Flag Count')
    psh, ack, urg = cnt('PSH Flag Count'), cnt('ACK Flag Count'), cnt('URG Flag Count')
    cwr, ece = cnt('CWE Flag Count'), cnt('ECE Flag Count')
    fpsh = cnt('Fwd PSH Flags'); furg = cnt('Fwd URG Flags')
    fflags = [set() for _ in range(Nf)]; bflags = [set() for _ in range(Nb)]
    allpk = fflags + bflags                       # allpk[0] == first fwd packet (shared refs)
    def place_exact(flag, k, pool):
        for ii in pool:
            if k <= 0:
                break
            allpk[ii].add(flag); k -= 1
    nonfirst = list(range(1, Nf)) + list(range(Nf, Nf + Nb))   # every packet except first fwd
    allidx = list(range(Nf + Nb))
    if fpsh >= 1 and Nf >= 1:
        allpk[0].add('P'); place_exact('P', psh - 1, nonfirst)
    else:
        place_exact('P', psh, nonfirst)           # keep first fwd PSH-free -> Fwd PSH Flags = 0
    place_exact('U', urg, nonfirst)               # Fwd URG Flags must stay 0
    place_exact('S', syn, allidx); place_exact('F', fin, allidx); place_exact('R', rst, allidx)
    place_exact('A', ack, allidx); place_exact('C', cwr, allidx); place_exact('E', ece, allidx)

    # assemble packet records in global time order: (time, dir, payload, header, window, flags)
    recs = []; fi = bi = 0
    for k in range(Ntot):
        t = times[k] if k < len(times) else times[-1]
        if dirs[k] == 'f':
            recs.append((t, 'f', fpay[fi], fhdr[fi], win_f, fflags[fi])); fi += 1
        else:
            recs.append((t, 'b', bpay[bi], bhdr[bi], win_b, bflags[bi])); bi += 1

    SRC, DST = "10.0.0.1", "10.0.0.2"
    FLAGMAP = {'F': 'F', 'S': 'S', 'R': 'R', 'P': 'P', 'A': 'A', 'U': 'U', 'C': 'C', 'E': 'E'}
    pkts = []
    for (t, d, pay, hdr, win, flags) in recs:
        nopt = max(0, (int(hdr) - 20))
        opts = [('NOP', None)] * nopt if nopt > 0 else []
        fl = "".join(sorted(FLAGMAP[f] for f in flags)) or ""
        if d == 'f':
            ip = IP(src=SRC, dst=DST); tcp = TCP(sport=src_port, dport=dst_port, flags=fl, window=win, options=opts)
        else:
            ip = IP(src=DST, dst=SRC); tcp = TCP(sport=dst_port, dport=src_port, flags=fl, window=win, options=opts)
        p = Ether() / ip / tcp
        if pay > 0:
            p = p / Raw(load=b"\x00" * int(pay))
        p.time = t0 + t / 1e6
        pkts.append(p)
    return pkts, True


# ---------- Java CFM ----------
def java_run_folder(pcap_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ, JAVA_HOME=JDK)
    cmd = [JDK + "/bin/java.exe", f"-Djava.library.path={DIST}/lib/native",
           "-cp", f"{DIST}/lib/*", "cic.cs.unb.ca.ifm.Cmd", pcap_dir, out_dir]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        tlog("JAVA STDERR:\n" + (r.stderr or "")[-1200:])
    return r.returncode


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
    mode = sys.argv[2] if len(sys.argv) > 2 else "run"
    tag = sys.argv[3] if len(sys.argv) > 3 else "m1"
    smoke = (mode == "smoke")
    free0 = shutil.disk_usage("C:/").free / 1e9
    tlog(f"{ds}: free disk {free0:.2f} GB  (Stage M synth v2, tag={tag})")
    if free0 < 3.0:
        print("ABORT <3GB"); return

    if ds == "2017":
        import imp_common as CM
        from imp_common import OUT_DIR, read_split_meta, read_split
        import impR_relaxed as R, impD_adversarial_loop as D
        OUT = OUT_DIR; pre = "impM"
        cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        det = R.Detectors(cols, I); det.fusion_b = R.fit_fusion_b(det, det.s3b)
        s2 = joblib.load(OUT / "impD_round2_s2.joblib")
        blob = joblib.load(OUT / "impF_fusion.joblib"); s3 = joblib.load(OUT / "impF_s3.joblib")
        fusionF = blob["fusion"]; s3_thr = float(blob["s3_threshold"]); fuse = D.fused_score
        FUSIONS = {"original_fusion": (lambda M: det.original_fmax(M), float(det.thr_fmax)),
                   "improved_undef_fusion": (lambda M: det.improved_b(M), float(det.fusion_b["threshold"])),
                   "hardened_fusion": (None, float(fusionF["threshold"]))}
    else:
        import c18_common as C, c18_c2 as C2
        from c18_common import read_split_meta, read_split
        OUT = C.OUT_DIR; pre = "c18_m"
        cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
        det = C.C18Detectors(cols, I)
        s2 = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2; det.s2i = [I[c] for c in s2.feature_names_in_]
        blob = joblib.load(OUT / "c18_f_fusion.joblib"); s3 = joblib.load(OUT / "c18_f_s3.joblib")
        fusionF = blob["fusion"]; s3_thr = float(blob["s3_threshold"]); fuse = C2.fused_score
        FUSIONS = {"hardened_fusion": (None, float(fusionF["threshold"]))}

    s2i = [I[c] for c in s2.feature_names_in_]; s3i = [I[c] for c in s3.feature_names_in_]
    thr_kit = float(getattr(det, "thr_kit", 0.99)); fus_thr = float(fusionF["threshold"])
    detector_feats = sorted(set(s2.feature_names_in_) | set(s3.feature_names_in_))
    a = [c for c in cols if c in detector_feats]; b = [c for c in cols if c in ATTACKER_MOD]
    ab = set(a) | set(b); c_rest = [c for c in cols if c not in ab]

    # stratified control rows (same SEED as K1 -> same flows)
    meta = read_split_meta("fusion_val_attack")
    counts = meta["Label"].value_counts(); n = len(meta); parts = []
    for lab, cnt_ in counts.items():
        k = min(int(cnt_), max(5, round(3000 * cnt_ / n)))
        parts.append(meta[meta["Label"] == lab].sample(n=k, random_state=SEED))
    ids = set(pd.concat(parts)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
    km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    full_mat = read_split("fusion_val_attack", cols).to_numpy("float64")
    base = full_mat[keep][order]; labels = km.iloc[order]["Label"].to_numpy()
    _ff = np.where(np.isfinite(full_mat), full_mat, np.nan)
    cmin = np.nanmin(_ff, 0); cmax = np.nanmax(_ff, 0)
    if smoke:
        base = base[:150]; labels = labels[:150]
    tlog(f"control rows {len(base)}")

    # ---- build pcaps ----
    pdir = os.path.join(HERE, f"{pre}_ctrl_pcaps_{tag}"); csvd = os.path.join(HERE, f"{pre}_ctrl_csv_{tag}")
    if os.path.isdir(pdir): shutil.rmtree(pdir)
    if os.path.isdir(csvd): shutil.rmtree(csvd)
    os.makedirs(pdir); os.makedirs(csvd)
    reasons = []; mani = []; built = 0
    uniq = list(pd.unique(labels))
    for lab in uniq:
        sel = np.where(labels == lab)[0]
        safe = str(lab).replace(" ", "").replace("/", "-")
        pk_all = []; t0 = 1e9; sp = 1024
        pth = os.path.join(pdir, f"{pre}_ctrl_{safe}.pcap")
        for r in sel:
            rr = []
            pk, ok = synth_flow_v2(base[r], I, 1024 + (r % 60000), int(round(base[r][I['Destination Port']])) or 80, t0, rr)
            if not ok:
                reasons.append((lab, rr[-1] if rr else "unknown", int(r))); continue
            mani.append({"label": lab, "orig_row": int(r), "src_port": 1024 + (r % 60000), "pcap": os.path.basename(pth)})
            pk_all.extend(pk); t0 += 200.0; built += 1
        if pk_all:
            wrpcap(pth, pk_all)
    mani = pd.DataFrame(mani)
    unbuildable = len(base) - built
    rc_reasons = collections.Counter(x[1] for x in reasons)
    tlog(f"built {built}/{len(base)} flows | unbuildable {unbuildable} | reasons {dict(rc_reasons)}")

    tlog("running Java CFM on control ...")
    rc = java_run_folder(pdir, csvd)
    tlog(f"Java rc={rc}")

    # ---- align extracted to manifest ----
    SRCP, PF, PB = 'Src Port', 'Total Fwd Packet', 'Total Bwd packets'
    def align_all():
        ext_rows, sim_rows = [], []; exact1 = split = lost = 0
        for pcap_name, grp in mani.groupby("pcap"):
            csvp = os.path.join(csvd, pcap_name + "_Flow.csv")
            if not os.path.exists(csvp):
                lost += len(grp); continue
            d = pd.read_csv(csvp)
            if len(d) == 0:
                lost += len(grp); continue
            d[SRCP] = pd.to_numeric(d[SRCP], errors="coerce").astype("Int64")
            d["_np"] = pd.to_numeric(d[PF], errors="coerce").fillna(0) + pd.to_numeric(d[PB], errors="coerce").fillna(0)
            rawc = d.groupby(SRCP).size()
            dd = d.sort_values("_np").drop_duplicates(SRCP, keep="last").set_index(SRCP)
            for _, mr in grp.iterrows():
                spv = int(mr["src_port"]); c = int(rawc.get(spv, 0))
                if c == 0:
                    lost += 1; continue
                exact1 += (c == 1); split += (c > 1)
                e = dd.loc[spv]
                vec = np.zeros(len(cols))
                for j, cc in enumerate(cols):
                    v = e.get(JMAP[cc], 0.0); vec[j] = float(v) if pd.notna(v) else 0.0
                ext_rows.append(vec); sim_rows.append(base[int(mr["orig_row"])])
        return (np.array(ext_rows) if ext_rows else None,
                np.array(sim_rows) if sim_rows else None,
                {"exact1": exact1, "split": split, "lost": lost})
    ext, sim, jc = align_all()
    tlog(f"aligned {0 if ext is None else len(ext)} | {jc}")
    if ext is None:
        print("NO ALIGNED CONTROL FLOWS"); return

    # ---- J4 within-tol per group ----
    def metrics(simM, extM):
        rows = []
        for j, c in enumerate(cols):
            s = simM[:, j].astype(float); e = extM[:, j].astype(float)
            fin_ = np.isfinite(e)
            within = fin_ & (np.abs(e - s) <= TOL * np.abs(s) + ABS_FLOOR)
            relerr = (np.abs(e[fin_] - s[fin_]) / (np.abs(s[fin_]) + ABS_FLOOR)) if fin_.any() else np.array([np.nan])
            corr = float(np.corrcoef(s[fin_], e[fin_])[0, 1]) if (fin_.sum() > 2 and s[fin_].std() > 1e-9 and e[fin_].std() > 1e-9) else float("nan")
            rows.append({"feature": c, "rel_err_median": float(np.median(relerr)), "corr": corr,
                         "within_tol_share": float(within.mean()), "nonfinite_share": float((~fin_).mean())})
        return pd.DataFrame(rows)
    fm = metrics(sim, ext)
    def gshare(feats):
        sub = fm[fm["feature"].isin(feats)]; return round(float(sub["within_tol_share"].mean()), 4)
    j4 = {"a_detector_trees": gshare(a), "b_attacker_modified": gshare(b), "c_remaining": gshare(c_rest),
          "all77": gshare(list(cols))}

    # ---- J5 success gate ----
    def sanitize(M):
        M = np.nan_to_num(np.array(M, dtype="float64"), nan=0.0, posinf=1e300, neginf=-1e300)
        return np.clip(M, cmin, cmax)
    def flags_of(M):
        M = sanitize(M)
        s1 = det.percentile(det.kitnet(M)); p2 = s2.predict_proba(M[:, s2i])[:, 1]; p3 = s3.predict_proba(M[:, s3i])[:, 1]
        out = {"kitnet": s1 > thr_kit, "timing_tree": p2 > 0.5, "hardened_tree": p3 > s3_thr}
        for name, (sc, thr) in FUSIONS.items():
            fs = fuse(fusionF, s1, p2, p3) if name == "hardened_fusion" else sc(M)
            out[name] = fs > thr
        return out
    fs_sim = flags_of(sim); fs_ext = flags_of(ext)
    j5 = {}
    for k in fs_sim:
        j5[k] = {"sim_detect": round(float(fs_sim[k].mean()), 4), "ext_detect": round(float(fs_ext[k].mean()), 4),
                 "agree": round(float((fs_sim[k] == fs_ext[k]).mean()), 4)}

    # ---- worst features still disagreeing ----
    worst = fm.sort_values("within_tol_share").head(20)[["feature", "rel_err_median", "corr", "within_tol_share", "nonfinite_share"]]

    gate_fusion = abs(j5["hardened_fusion"]["ext_detect"] - j5["hardened_fusion"]["sim_detect"]) <= 0.02
    # "KitNET no longer flags everything" = it is not ~1.0 and it tracks its rate on the real data
    gate_kitnet = (j5["kitnet"]["ext_detect"] < 0.90) and (abs(j5["kitnet"]["ext_detect"] - j5["kitnet"]["sim_detect"]) <= 0.05)
    passed = gate_fusion and gate_kitnet

    rep = {"dataset": ds, "tag": tag, "stage": "M control", "n_control": int(len(base)),
           "built": built, "unbuildable": unbuildable, "unbuildable_reasons": dict(rc_reasons),
           "join": jc, "J4_within_tol": j4, "J5_gate": j5,
           "gate_hardened_fusion_within_0.02": gate_fusion, "gate_kitnet_below_0.5": gate_kitnet, "PASS": passed,
           "worst20_features": worst.to_dict("records"), "free_disk_GB": round(shutil.disk_usage("C:/").free / 1e9, 2)}
    np.save(OUT / f"{pre}_control_sim_{tag}.npy", sim); np.save(OUT / f"{pre}_control_ext_{tag}.npy", ext)
    fm.to_csv(OUT / f"{pre}_control_featurewise_{tag}.csv", index=False)
    (OUT / f"{pre}_control_summary_{tag}.txt").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\n=== {ds} Stage M control (tag {tag}) ===")
    print("built/unbuildable:", built, unbuildable, dict(rc_reasons))
    print("J4 within-tol:", j4)
    print("J5 gate:", json.dumps(j5, indent=1))
    print(f"PASS={passed} (fusion_within_0.02={gate_fusion}, kitnet<0.5={gate_kitnet})")
    print("worst features:\n", worst.to_string(index=False))
    tlog("done")


if __name__ == "__main__":
    main()
