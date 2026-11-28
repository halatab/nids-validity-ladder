"""Stage N1 deliverable 2: re-run H0 (hill-climb) + H2 (DE) against the hardened fusion, with the
EXTENDED repair inside the search loop (ExtBuilder). Evaluate resulting flows in feature space vs
original fusion, improved undefended fusion, hardened tree, hardened fusion. Compare power vs the
OLD checker. VALIDATION ONLY; thresholds/models unchanged.  args: ds [mode]
"""
import os, sys, json, time, shutil, warnings
from datetime import datetime
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
from step6_checks import any_violation
import stageN as N
import impV_validity as V
import he_attackers as HE
SEED = 42
_T0 = time.perf_counter()
def tlog(m): print(f"[t+{time.perf_counter()-_T0:7.1f}s {datetime.now():%H:%M:%S}] {m}", flush=True)

ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
mode = sys.argv[2] if len(sys.argv) > 2 else "run"
smoke = (mode == "smoke")
q, n3 = (6, 300) if smoke else (200, 3000)
sfx = "_smoke" if smoke else ""

if ds == "2017":
    import imp_common as CM; from imp_common import OUT_DIR, read_split, read_split_meta
    import impR_relaxed as R, impS_regression as S, impD_adversarial_loop as D
    OUT = OUT_DIR; pre = "impN"
    cols = CM.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = R.Detectors(cols, I); det.fusion_b = R.fit_fusion_b(det, det.s3b)
    r2_s2 = joblib.load(OUT / "impD_round2_s2.joblib"); blobF = joblib.load(OUT / "impF_fusion.joblib"); s3F = joblib.load(OUT / "impF_s3.joblib")
    fusionF = blobF["fusion"]; s3_thr = float(blobF["s3_threshold"])
    s2i = [I[c] for c in r2_s2.feature_names_in_]; s3i = [I[c] for c in s3F.feature_names_in_]
    OLD = {"H0": OUT / "impF_main_fusion_H0_hillclimb_q200.npy", "H2": OUT / "impF_main_fusion_H2_de_q200.npy"}
    def fus(raw):
        s1 = det.percentile(det.kitnet(raw))
        return D.fused_score(fusionF, s1, r2_s2.predict_proba(raw[:, s2i])[:, 1], s3F.predict_proba(raw[:, s3i])[:, 1])
    TARGETS = {"original_fusion": (lambda m: det.original_fmax(m), float(det.thr_fmax)),
               "improved_undef_fusion": (lambda m: det.improved_b(m), float(det.fusion_b["threshold"])),
               "hardened_tree": (lambda m: s3F.predict_proba(m[:, s3i])[:, 1], s3_thr),
               "hardened_fusion": (fus, float(fusionF["threshold"]))}
    level1 = lambda bb: S.level1_seed(bb, cols, I)
else:
    import c18_common as C, c18_c2 as C2
    from c18_common import read_split, read_split_meta
    OUT = C.OUT_DIR; pre = "c18_n"
    cols = C.feature_columns(); I = {c: i for i, c in enumerate(cols)}
    det = C.C18Detectors(cols, I)
    s2a = joblib.load(OUT / "c18_c2_s2aug.joblib"); det.s2 = s2a; det.s2i = [I[c] for c in s2a.feature_names_in_]
    blobF = joblib.load(OUT / "c18_f_fusion.joblib"); s3F = joblib.load(OUT / "c18_f_s3.joblib")
    fusionF = blobF["fusion"]; s3_thr = float(blobF["s3_threshold"])
    s2i = det.s2i; s3i = [I[c] for c in s3F.feature_names_in_]
    OLD = {"H0": OUT / "c18_f_main_fusion_H0_hillclimb_q200.npy", "H2": OUT / "c18_f_main_fusion_H2_de_q200.npy"}
    def fus(raw):
        s1 = det.percentile(det.kitnet(raw))
        return C2.fused_score(fusionF, s1, s2a.predict_proba(raw[:, s2i])[:, 1], s3F.predict_proba(raw[:, s3i])[:, 1])
    TARGETS = {"hardened_tree": (lambda m: s3F.predict_proba(m[:, s3i])[:, 1], s3_thr),
               "hardened_fusion": (fus, float(fusionF["threshold"]))}
    level1 = lambda bb: (lambda t: (list(t[0]),) + t[1:])(C2.level1_seed_2018(bb, I))
    import impR_relaxed as R

# stratified base (same seed/order used across stages)
meta = read_split_meta("fusion_val_attack")
cnts = meta["Label"].value_counts(); nmeta = len(meta); parts = []
for lab, cc in cnts.items():
    k = min(int(cc), max(5, round(3000 * cc / nmeta))); parts.append(meta[meta["Label"] == lab].sample(n=k, random_state=SEED))
ids = set(pd.concat(parts)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
base = read_split("fusion_val_attack", cols).to_numpy("float64")[keep][order]
if smoke: base = base[:n3]
tlog(f"{ds} base rows {len(base)}")

# window-rule ranges
WF, WB, PF, PB = V.WF, V.WB, V.PF, V.PB
benign = read_split("benign_train", cols).to_numpy("float64")
wlo = benign[:, [I[c] for c in (WF, WB)]].min(0); whi = benign[:, [I[c] for c in (WF, WB)]].max(0)
btr = read_split("benign_train", V.TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
Itr = {c: i for i, c in enumerate(V.TCP_FLAGS + [WF, WB, PF, PB])}
tcp_tr = (btr[:, [Itr[f] for f in V.TCP_FLAGS]] > 0).any(1)
tcp_lo = np.zeros(2); tcp_hi = np.zeros(2)
for k, (w, p) in enumerate(((WF, PF), (WB, PB))):
    sel = tcp_tr & (btr[:, Itr[p]] > 0); v = btr[sel, Itr[w]]; tcp_lo[k] = v.min(); tcp_hi[k] = v.max()
benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()

mc, lo_m, span_m, mlo, mhi, seed = level1(base)
wlo_row, whi_row = V.per_row_window_bounds(base, I, tcp_lo, tcp_hi, benign_lo, benign_hi)
args = (base, cols, I, lo_m, span_m, mc, mlo, mhi, wlo, whi, seed)
builder = N.ExtBuilder(*args, win_lo_row=wlo_row, win_hi_row=whi_row)

def run(atk):
    p = OUT / f"{pre}_hardfusion_{atk}_q{q}{sfx}.npy"
    if p.exists(): return np.load(p)
    if atk == "H0":
        R.QUERIES = q; _, fin = R.search(det, fus, builder, 3.0, True, f"{pre}_{atk}")
    else:
        fin = HE.de_search(det, fus, builder, 3.0, f"{pre}_{atk}", q, seed=SEED)
    np.save(p, fin); return fin

clean = {nm: float((sc(base) > thr).mean()) for nm, (sc, thr) in TARGETS.items()}
report = {"dataset": ds, "mode": mode, "n": int(len(base)), "attack_target": "hardened_fusion",
          "budget": "+300%", "repair": "extended (Stage N)", "clean_detect": {k: round(v, 4) for k, v in clean.items()},
          "attackers": {}}
for atk in ("H0", "H2"):
    fin = run(atk); tlog(f"{atk} attack done")
    exvm = N.ext_violation_masks(fin, I); ext_viol = int(np.column_stack(list(exvm.values())).any(1).sum())
    base_viol = int(any_violation(pd.DataFrame(fin, columns=cols)).sum())
    old = np.load(OLD[atk]); old = old[:len(base)]
    rec = {"validity_ext_rule_violations": ext_viol, "base_ordering_violations": base_viol, "models": {}}
    for nm, (sc, thr) in TARGETS.items():
        new_det = float((sc(fin) > thr).mean())
        rec["models"][nm] = {"clean": round(clean[nm], 4), "attacked_detect": round(new_det, 4),
                             "drop_from_clean": round(clean[nm] - new_det, 4)}
    # power vs OLD checker (hardened fusion detection: higher = weaker attack)
    old_hf = float((TARGETS["hardened_fusion"][0](old) > TARGETS["hardened_fusion"][1]).mean())
    rec["hardened_fusion_old_checker_detect"] = round(old_hf, 4)
    rec["power_lost_vs_old_checker"] = round(rec["models"]["hardened_fusion"]["attacked_detect"] - old_hf, 4)
    report["attackers"][atk] = rec
    tlog(f"{atk}: ext_viol {ext_viol} | hardened_fusion new {rec['models']['hardened_fusion']['attacked_detect']} old {old_hf}")

(OUT / f"{pre}_attack_summary{sfx}.txt").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=1, default=str))
tlog(f"{ds} N attack done; free {shutil.disk_usage('C:/').free/1e9:.2f} GB")
