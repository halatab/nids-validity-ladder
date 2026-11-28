"""Stage C (CSE-CIC-IDS2018 confirmatory) shared module.

Dataset-parameterized port of the 2017 improved-fusion pipeline. The attack ENGINE
(Builder / FullRelaxedBuilder / RuleFullRelaxedBuilder / search / repair_np / the
logistic-fusion selection rule) is reused UNCHANGED from the 2017 scripts, because it
operates on numpy arrays + feature-NAME lists + a detector object. Everything that was
2017-specific (KitNET, S2, S3b, surrogate, generator, checker tolerances, the frozen
fusion) is retrained / recalibrated here on 2018 data only.

Splits live in results2018/splits/ ; outputs go to results2018/ with the prefix c18_.
A hard guard refuses to read any *_test split unless an explicit allow_test=True is
passed (used ONLY by the single frozen test run, after the prereg hash is written).

Feature selection is BY NAME: the 2018 splits carry the identical 77 feature names and
order as 2017, so the 2017 MODIFIABLE / FUNCTIONAL partition and the S2 (20 time-only)
and S3b (33 functional, no Destination Port) name lists are reused verbatim.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from step6_config import FUNCTIONAL_FEATURES, MODIFIABLE_FEATURES, TIMING_FEATURES
from step6_checks import NON_NEGATIVE, ORDERING_RULES, TOLERANT_CHECKS

SEED = 42
SPLIT_DIR = Path("results2018/splits")
OUT_DIR = Path("results2018")
PREFIX = "c18_"

# ---- training-recipe constants (identical to the 2017 recipe) -------------------
N_BENIGN_TRAIN = 200_000          # trees: benign rows (step3b)
N_KITNET_TRAIN = 200_000          # KitNET training rows (step2c/step4b)
KIT_MAX_AE = 10
KIT_FM_GRACE = 5_000
KIT_AD_GRACE = 50_000
TREE_MAX_DEPTH = 8
RANDOM_STATE = 42
N_BENIGN_ATTACKER = 100_000       # surrogate / GAN benign sample
TARGET_FPR = 0.01

# ---- feature-name lists (BY NAME; identical across 2017/2018) -------------------
S2_FEATURES = ['Flow Duration', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
               'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
               'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
               'Flow Packets/s', 'Active Mean', 'Active Std', 'Idle Mean', 'Idle Std']
S3B_FEATURES = [c for c in FUNCTIONAL_FEATURES if c != "Destination Port"]   # 33, no port

WINDOWS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]
WF, WB = WINDOWS
PF, PB = "Total Fwd Packets", "Total Backward Packets"
TCP_FLAGS = ["SYN Flag Count", "FIN Flag Count", "RST Flag Count",
             "PSH Flag Count", "ACK Flag Count", "URG Flag Count"]

TEST_TOKENS = ("benign_test", "attack_test", "_test")


# ---- feature order / partition --------------------------------------------------
def feature_order():
    import pyarrow.parquet as pq
    return list(pq.ParquetFile(SPLIT_DIR / "benign_train.parquet").schema_arrow.names)


def feature_columns():
    cols = feature_order()
    modifiable, functional = set(MODIFIABLE_FEATURES), set(FUNCTIONAL_FEATURES)
    overlap = modifiable & functional
    missing = (modifiable | functional) - set(cols)
    uncovered = set(cols) - (modifiable | functional)
    if overlap or missing or uncovered:
        raise ValueError(f"2018 partition mismatch: overlap={overlap}, not-in-data={missing}, uncovered={uncovered}")
    return cols


def build_idx(columns):
    return {c: i for i, c in enumerate(columns)}


# ---- test-guarded reader --------------------------------------------------------
def _is_test(name):
    low = str(name).lower()
    return any(tok in low for tok in TEST_TOKENS)


def read_split(name, columns=None, allow_test=False):
    if _is_test(name) and not allow_test:
        raise RuntimeError(f"Stage C development is validation-only: refusing test split {name!r}. "
                           "The single frozen test run must pass allow_test=True explicitly.")
    return pd.read_parquet(SPLIT_DIR / f"{name}.parquet", columns=columns)


def read_split_meta(name, allow_test=False):
    if _is_test(name) and not allow_test:
        raise RuntimeError(f"refusing test meta {name!r} during development.")
    return pd.read_parquet(SPLIT_DIR / f"{name}_meta.parquet")


# ---- TCP-window validity rule (flag-count proxy; Protocol dropped in cleaning) --
def tcp_evidence(arr, I):
    return (arr[:, [I[f] for f in TCP_FLAGS]] > 0).any(axis=1)


def per_row_window_bounds(arr, I, tcp_lo, tcp_hi, benign_lo, benign_hi):
    tcp = tcp_evidence(arr, I)
    lo = np.zeros((len(arr), 2)); hi = np.zeros((len(arr), 2))
    for k, pcol in ((0, PF), (1, PB)):
        use = tcp & (arr[:, I[pcol]] > 0)
        lo[:, k] = np.where(use, tcp_lo[k], benign_lo[k])
        hi[:, k] = np.where(use, tcp_hi[k], benign_hi[k])
    return lo, hi


def window_rule_violation(arr, I, tcp_lo, tcp_hi):
    tcp = tcp_evidence(arr, I)
    v = np.zeros(len(arr), bool)
    for k, (wcol, pcol) in enumerate(((WF, PF), (WB, PB))):
        bad = tcp & (arr[:, I[pcol]] > 0) & ((arr[:, I[wcol]] < tcp_lo[k]) | (arr[:, I[wcol]] > tcp_hi[k]))
        v |= bad
    return v


def window_rule_benign_rejection(columns, I):
    """Share of benign TRAIN+VAL TCP-evidence+packets flows with Init_Win == -1 (must be ~0)."""
    out = {}
    for split in ("benign_train", "benign_val"):
        a = read_split(split, TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
        II = {c: i for i, c in enumerate(TCP_FLAGS + [WF, WB, PF, PB])}
        tcp = (a[:, [II[f] for f in TCP_FLAGS]] > 0).any(1)
        tot = 0; m1 = 0
        for w, p in ((WF, PF), (WB, PB)):
            sel = tcp & (a[:, II[p]] > 0)
            tot += int(sel.sum()); m1 += int((sel & (a[:, II[w]] == -1)).sum())
        out[split] = {"tcp_pkts_flows": tot, "win_minus1": m1,
                      "rejection_share": (m1 / tot) if tot else float("nan")}
    return out


# ---- benign-TCP window range + global benign range (for the rule bounds) --------
def benign_window_ranges(columns, I):
    a = read_split("benign_train", TCP_FLAGS + [WF, WB, PF, PB]).to_numpy("float64")
    II = {c: i for i, c in enumerate(TCP_FLAGS + [WF, WB, PF, PB])}
    tcp = (a[:, [II[f] for f in TCP_FLAGS]] > 0).any(1)
    tcp_lo = np.zeros(2); tcp_hi = np.zeros(2); p5 = np.zeros(2)
    for k, (w, p) in enumerate(((WF, PF), (WB, PB))):
        sel = tcp & (a[:, II[p]] > 0); v = a[sel, II[w]]
        tcp_lo[k] = v.min(); tcp_hi[k] = v.max(); p5[k] = np.percentile(v, 5)
    benign_lo = np.array([-1.0, -1.0]); benign_hi = tcp_hi.copy()
    return tcp_lo, tcp_hi, p5, benign_lo, benign_hi


# ---- checker tolerance recalibration (on 2018 benign_train only) ----------------
def recalibrate_checker(columns, target_pass=0.999, abs_tol=1000.0):
    """Pick the smallest rel tolerance for the 3 duration checks letting >= target_pass of
    2018 benign_train pass ALL checks (abs fixed at 1 ms as in 2017). Strict checks stay
    strict. Returns (tol_dict, report_df)."""
    df = read_split("benign_train", columns)
    n = len(df)
    # non-negative + strict ordering violations (independent of rel)
    neg = np.zeros(n, bool)
    for c in NON_NEGATIVE:
        neg |= df[c].to_numpy() < 0.0
    strict_viol = neg.copy()
    strict_detail = {"any_negative": int(neg.sum())}
    for name, (larger, smaller) in ORDERING_RULES.items():
        if name in TOLERANT_CHECKS:
            continue
        m = df[smaller].to_numpy() > df[larger].to_numpy()
        strict_detail[name] = int(m.sum()); strict_viol |= m
    # tolerant duration checks: find smallest rel giving target pass jointly
    def tol_viol(rel):
        v = np.zeros(n, bool)
        for name in TOLERANT_CHECKS:
            larger, smaller = ORDERING_RULES[name]
            big = df[larger].to_numpy(); small = df[smaller].to_numpy()
            v |= small > big + rel * np.abs(big) + abs_tol
        return v
    chosen_rel = None
    for rel in [0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1]:
        passed = float((~(strict_viol | tol_viol(rel))).mean())
        if passed >= target_pass:
            chosen_rel = rel; break
    if chosen_rel is None:
        chosen_rel = 0.1
    tol = {"neg_tol": 0.0, "rel": chosen_rel, "abs": abs_tol}
    final_pass = float((~(strict_viol | tol_viol(chosen_rel))).mean())
    rep = {"rows": n, "chosen_rel": chosen_rel, "abs_tol": abs_tol,
           "benign_pass_share": round(final_pass, 6),
           "benign_rejection_share": round(1 - final_pass, 6),
           "strict_violations": strict_detail}
    return tol, rep


# ---- paths for trained 2018 artifacts ------------------------------------------
KIT_MODEL = OUT_DIR / "c18_kitnet_model.joblib"
KIT_REF = OUT_DIR / "c18_kitnet_reference.npy"
S2_CLEAN = OUT_DIR / "c18_s2_clean.joblib"
S3B_CLEAN = OUT_DIR / "c18_s3b_clean.joblib"
SURROGATE = OUT_DIR / "c18_surrogate_rf.joblib"
GENERATOR = OUT_DIR / "c18_generator.pt"
GENERATOR_META = OUT_DIR / "c18_generator_meta.joblib"


# ---- 2018 detector object (same interface as impR_relaxed.Detectors) -----------
class C18Detectors:
    """Loads the trained 2018 KitNET + S1 reference + S2/S3 trees. S2/S3 are swapped
    for augmented versions by the Stage-D-recipe step; `fusion_b` is set after fit."""

    def __init__(self, columns, I, s2_model=None, s3b_model=None):
        import joblib
        self.columns, self.I = columns, I
        self.net = joblib.load(KIT_MODEL)
        self.ref = np.load(KIT_REF)
        self.s2 = s2_model if s2_model is not None else joblib.load(S2_CLEAN)
        self.s3b = s3b_model if s3b_model is not None else joblib.load(S3B_CLEAN)
        self.s2i = [I[c] for c in self.s2.feature_names_in_]
        self.s3bi = [I[c] for c in self.s3b.feature_names_in_]
        self.fusion_b = None

    def kitnet(self, raw):
        out = np.empty(len(raw))
        for i in range(len(raw)):
            out[i] = self.net.execute(raw[i])
        return out

    def percentile(self, rmse):
        return np.searchsorted(self.ref, rmse, side="right") / len(self.ref)

    def s3b_score(self, raw):
        return self.s3b.predict_proba(raw[:, self.s3bi])[:, 1]

    def kitnet_alone(self, raw, rmse=None):
        rmse = self.kitnet(raw) if rmse is None else rmse
        return self.percentile(rmse)
