"""Stage N1 deliverable 1: each extended rule's violation count BEFORE and AFTER repair_ext,
on the OLD H0/H2 flows (impF/c18_f main-fusion arrays). VALIDATION ONLY.  args: ds"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
import stageN as N

ds = sys.argv[1] if len(sys.argv) > 1 else "2017"
if ds == "2017":
    import imp_common as CM; from imp_common import OUT_DIR
    OUT = OUT_DIR; cols = CM.feature_columns()
    ARR = {"H0": OUT / "impF_main_fusion_H0_hillclimb_q200.npy", "H2": OUT / "impF_main_fusion_H2_de_q200.npy"}
else:
    import c18_common as C; OUT = C.OUT_DIR; cols = C.feature_columns()
    ARR = {"H0": OUT / "c18_f_main_fusion_H0_hillclimb_q200.npy", "H2": OUT / "c18_f_main_fusion_H2_de_q200.npy"}
I = {c: i for i, c in enumerate(cols)}

out = {"dataset": ds, "attackers": {}}
for atk, p in ARR.items():
    a = np.load(p)
    before = N.ext_violation_masks(a, I)
    rep = N.repair_ext(a.copy(), I)
    after = N.ext_violation_masks(rep, I)
    rows = {}
    for k in before:
        rows[k] = {"before": int(before[k].sum()), "after": int(after[k].sum())}
    unrep = int(N.unrepairable(a, I).sum())
    out["attackers"][atk] = {"n": int(len(a)), "unrepairable_rejected": unrep, "rules": rows}
    print(f"\n==== {ds} {atk} (n={len(a)}) unrepairable={unrep} ====")
    print(f"{'rule':34s} {'before':>8} {'after':>8}")
    for k, v in rows.items():
        print(f"{k:34s} {v['before']:>8} {v['after']:>8}")

(OUT / f"stageN_counts_{ds}.txt").write_text(json.dumps(out, indent=2))
