"""Stage N5a joint-plausibility (kNN) post-hoc check on E's evaders. For each attack type: standardise
all features on real TRAIN flows of that type; distance = mean Euclidean distance to the k=5 nearest
real TRAIN flows of the same type. Threshold = 95th percentile of that distance for real HELD-OUT
flows of the type. A flow PASSES if below threshold. Reports held-out pass share, E-evader pass share
(per type + overall) at envelope 1-99 and type-only for seeds 5-9, and the fusion detection when only
joint-plausible evaders count as evasions. Post-hoc: no change to attacker/models.  args: ds"""
import os, sys, json, warnings
from datetime import datetime
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import stageN4_common as K
def tlog(m): print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)
ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
KNN = 5
c = K.setup(ds)
pre = "impN5" if ds == "2017" else "c18_n5"

# same train/held-out split as the RF (seed 42, 30% held-out)
Xtr, Xte, ytr, yte = train_test_split(c.att_s, c.att_lab, test_size=0.3, random_state=K.SEED, stratify=c.att_lab)

# per-type scaler + kNN on TRAIN, threshold from HELD-OUT 95th pct
scaler, nn, thr95, holdout_pass = {}, {}, {}, {}
for t in sorted(set(ytr)):
    Xt = Xtr[ytr == t]
    if len(Xt) < KNN + 1:
        scaler[t] = None; continue
    sc = StandardScaler().fit(Xt); scaler[t] = sc
    nbr = NearestNeighbors(n_neighbors=KNN).fit(sc.transform(Xt)); nn[t] = nbr
    He = Xte[yte == t]
    if len(He) == 0: thr95[t] = np.inf; holdout_pass[t] = None; continue
    dist_ho = nbr.kneighbors(sc.transform(He))[0].mean(1)   # mean dist to 5 NN
    thr95[t] = float(np.percentile(dist_ho, 95))
    holdout_pass[t] = round(float((dist_ho < thr95[t]).mean()), 4)   # ~0.95 by construction
# overall held-out pass (pooled)
ho_all = []
for t in nn:
    He = Xte[yte == t]
    if len(He) == 0: continue
    d = nn[t].kneighbors(scaler[t].transform(He))[0].mean(1); ho_all.append(d < thr95[t])
holdout_overall = round(float(np.concatenate(ho_all).mean()), 4) if ho_all else None
tlog(f"held-out overall joint-pass {holdout_overall}")

def joint_pass(flows, labs):
    out = np.zeros(len(labs), bool)
    for t in set(labs):
        m = labs == t
        if t not in nn: out[m] = False; continue
        d = nn[t].kneighbors(scaler[t].transform(c.san(flows[m])))[0].mean(1)
        out[m] = d < thr95[t]
    return out

# base + labels (same as N5a)
import pandas as pd
meta = c.rsm("fusion_val_attack"); cc = meta["Label"].value_counts(); nm = len(meta); P = []
for lab, cnt in cc.items(): P.append(meta[meta["Label"] == lab].sample(n=min(int(cnt), max(5, round(1000 * cnt / nm))), random_state=K.SEED))
ids = set(pd.concat(P)["row_id"]); keep = meta["row_id"].isin(ids).to_numpy()
km = meta[keep].reset_index(drop=True); order = np.argsort(km["row_id"].to_numpy(), kind="stable")
labels = km.iloc[order]["Label"].to_numpy()
base = c.rs("fusion_val_attack", c.cols).to_numpy("float64")[keep][order]

report = {"dataset": ds, "k": KNN, "holdout_joint_pass_overall": holdout_overall,
          "holdout_joint_pass_per_type": holdout_pass, "levels": {}}
LVL = {"B_1_99": ("B", "1_99"), "B_type_only": ("B", "type_only")}
N2 = [f"N2_s{s}" for s in K.N2_SEEDS]
for lv, (knob, level) in LVL.items():
    val = K.make_validator(c, labels, knob, level, base=base)
    per_seed_pass = []; per_seed_det_joint = []; bytype_pass = {}
    for name in N2:
        p = c.OUT / f"{pre}_E_{lv}_{name}_q200.npy"
        if not p.exists(): continue
        fin = np.load(p); s3, fusion, thr = c.targets[name]
        valid = val(fin); evades = K.fuse_score_for(c, s3, fusion, fin) <= thr; succ = valid & evades
        jp = joint_pass(fin, labels)
        ev_mask = succ; n_ev = int(ev_mask.sum())
        pass_share = float(jp[ev_mask].mean()) if n_ev else None
        per_seed_pass.append(pass_share)
        # detection if only joint-plausible evaders count as evasions
        det_joint = 1.0 - float((succ & jp).mean())
        per_seed_det_joint.append(det_joint)
        # per-type (pooled across seeds)
        for t in sorted(set(labels[ev_mask])):
            mm = ev_mask & (labels == t);
            bytype_pass.setdefault(str(t), []).append(float(jp[mm].mean()) if mm.sum() else None)
    def agg(v):
        a = np.array([x for x in v if x is not None], float)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4)} if len(a) else None
    bt = {t: agg(v) for t, v in bytype_pass.items()}
    report["levels"][lv] = {
        "E_evader_joint_pass_share_mean_std": agg(per_seed_pass),
        "fusion_detection_joint_gated_mean_std": agg(per_seed_det_joint),
        "per_seed_joint_pass": [round(x, 4) if x is not None else None for x in per_seed_pass],
        "per_seed_detection_joint_gated": [round(x, 4) for x in per_seed_det_joint],
        "per_type_joint_pass": bt}
    tlog(f"{lv}: evader joint-pass {agg(per_seed_pass)} | detection(joint-gated) {agg(per_seed_det_joint)}")

jp199 = report["levels"].get("B_1_99", {}).get("E_evader_joint_pass_share_mean_std")
report["note"] = ("VERY LOW E-evader joint-plausibility: most E evaders are NOT globally realistic (far from real flows in standardized feature space)."
                  if (jp199 and jp199["mean"] < 0.2) else "See per-level shares.")
(c.OUT / f"{pre}a_joint.txt").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=1, default=str)); tlog("N5a joint done")
