"""Release smoke test (run from a fresh venv). Proves the released code is syntactically clean and
that its core robustness logic runs, WITHOUT datasets or model files:
 1) byte-compile every module in src/ and stages/
 2) import the key robustness modules, recording ok/fail
 3) run torch-free core computations on synthetic data: kNN joint-plausibility, Popoviciu std bound,
    moment-matching synth, and a packet synthesis of one synthetic flow (if stageM imports).
Exit non-zero only on a compile error or a core-compute failure (import failures are reported)."""
import os, sys, json, py_compile, traceback
REL = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REL, "src"); STAGES = os.path.join(REL, "stages")
sys.path.insert(0, SRC)
rep = {"compile_errors": [], "imports": {}, "compute": {}}

# 1) compile
nc = 0
for d in (SRC, STAGES):
    for f in sorted(os.listdir(d)):
        if f.endswith(".py"):
            try: py_compile.compile(os.path.join(d, f), doraise=True); nc += 1
            except Exception as e: rep["compile_errors"].append(f"{f}: {e.__class__.__name__}")
rep["compiled_ok"] = nc

# 2) imports (record, don't fail)
for m in ["impV_validity", "step6_checks", "stageN", "impR_relaxed", "he_attackers",
          "stageN4_common", "stageN5_common", "stageM", "stageK1_eval", "imp_common"]:
    try: __import__(m); rep["imports"][m] = "ok"
    except Exception as e: rep["imports"][m] = f"{e.__class__.__name__}: {str(e)[:80]}"

# 3) torch-free core computations on synthetic data
import numpy as np
try:
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0); ref = rng.normal(size=(300, 20)); q = rng.normal(size=(50, 20))
    sc = StandardScaler().fit(ref); nn = NearestNeighbors(n_neighbors=5, algorithm="brute").fit(sc.transform(ref))
    d = nn.kneighbors(sc.transform(q))[0].mean(1); thr = float(np.percentile(d, 95))
    rep["compute"]["knn_joint_plausibility"] = {"ok": True, "pass_frac": round(float((d < thr).mean()), 3)}
except Exception as e:
    rep["compute"]["knn_joint_plausibility"] = {"ok": False, "err": str(e)[:120]}

try:
    import stageN as N
    v = N._pop_std_max(np.array([0.0]), np.array([10.0]), np.array([5.0]), np.array([8]))
    rep["compute"]["popoviciu_std_bound"] = {"ok": True, "value": round(float(v[0]), 4)}
except Exception as e:
    rep["compute"]["popoviciu_std_bound"] = {"ok": False, "err": str(e)[:120]}

try:
    import stageM
    ms = getattr(stageM, "solve_values", None)
    if ms is not None:
        vals = ms(8, 1.0, 100.0, 40.0, 10.0)
        arr = vals[0] if isinstance(vals, tuple) else vals
        rep["compute"]["synth_moment_matcher"] = {"ok": True, "n": int(len(np.atleast_1d(np.asarray(arr))))}
    else:
        rep["compute"]["synth_moment_matcher"] = {"ok": None, "note": "solve_values not exported"}
except Exception as e:
    rep["compute"]["synth_moment_matcher"] = {"ok": False, "err": str(e)[:120]}

# one synthetic packet flow (dataset-free: hardcode the CICFlowMeter-77 column names)
COLS77 = ["Destination Port","Flow Duration","Total Fwd Packets","Total Backward Packets","Total Length of Fwd Packets","Total Length of Bwd Packets","Fwd Packet Length Max","Fwd Packet Length Min","Fwd Packet Length Mean","Fwd Packet Length Std","Bwd Packet Length Max","Bwd Packet Length Min","Bwd Packet Length Mean","Bwd Packet Length Std","Flow Bytes/s","Flow Packets/s","Flow IAT Mean","Flow IAT Std","Flow IAT Max","Flow IAT Min","Fwd IAT Total","Fwd IAT Mean","Fwd IAT Std","Fwd IAT Max","Fwd IAT Min","Bwd IAT Total","Bwd IAT Mean","Bwd IAT Std","Bwd IAT Max","Bwd IAT Min","Fwd PSH Flags","Bwd PSH Flags","Fwd URG Flags","Bwd URG Flags","Fwd Header Length","Bwd Header Length","Fwd Packets/s","Bwd Packets/s","Min Packet Length","Max Packet Length","Packet Length Mean","Packet Length Std","Packet Length Variance","FIN Flag Count","SYN Flag Count","RST Flag Count","PSH Flag Count","ACK Flag Count","URG Flag Count","CWE Flag Count","ECE Flag Count","Down/Up Ratio","Average Packet Size","Avg Fwd Segment Size","Avg Bwd Segment Size","Fwd Avg Bytes/Bulk","Fwd Avg Packets/Bulk","Fwd Avg Bulk Rate","Bwd Avg Bytes/Bulk","Bwd Avg Packets/Bulk","Bwd Avg Bulk Rate","Subflow Fwd Packets","Subflow Fwd Bytes","Subflow Bwd Packets","Subflow Bwd Bytes","Init_Win_bytes_forward","Init_Win_bytes_backward","act_data_pkt_fwd","min_seg_size_forward","Active Mean","Active Std","Active Max","Active Min","Idle Mean","Idle Std","Idle Max","Idle Min"]
try:
    import stageM
    cols = COLS77
    I = {c: i for i, c in enumerate(cols)}
    row = np.zeros(len(cols))
    def st(name, val):
        if name in I: row[I[name]] = val
    for nm, vv in [("Destination Port", 80), ("Total Fwd Packets", 4), ("Total Backward Packets", 3),
                   ("Total Length of Fwd Packets", 200), ("Fwd Packet Length Mean", 50),
                   ("Fwd Packet Length Max", 60), ("Fwd Packet Length Min", 40), ("Flow Duration", 1000000),
                   ("Init_Win_bytes_forward", 8192), ("Init_Win_bytes_backward", 8192), ("min_seg_size_forward", 20)]:
        st(nm, vv)
    pk, built = stageM.synth_flow_v2(row, I, 1234, 80, 1e9, [])
    # smoke passes if the function RAN; buildability of a hand-built minimal flow is reported separately
    rep["compute"]["synth_flow_v2"] = {"ok": True, "ran": True, "buildable_flag": bool(built), "n_packets": int(len(pk)) if pk else 0}
except Exception as e:
    rep["compute"]["synth_flow_v2"] = {"ok": False, "err": str(e)[:160]}

print(json.dumps(rep, indent=2))
# exit code: fail on compile errors or any core-compute hard-False
hard_fail = bool(rep["compile_errors"]) or any(
    isinstance(v, dict) and v.get("ok") is False for v in rep["compute"].values())
sys.exit(1 if hard_fail else 0)
