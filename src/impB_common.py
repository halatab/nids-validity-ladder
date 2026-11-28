"""Stage B shared helpers: evaluate the FROZEN improved design on 2017 TEST rows.

Stage B is the test stage, so it is allowed to read test splits (Stage A's guard was
for the design stage only). Both frozen files are checksum-gated before anything runs.
Nothing is retuned; the improved logistic fusion is reconstructed from the frozen
coefficients, and the original fusion_max is read from the original frozen file.
"""

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from step5a_fusion_tune import benign_percentile

RESULTS = Path("results")
OUT_DIR = Path("results_improved")
IMP_FROZEN = OUT_DIR / "imp_fusion_frozen.joblib"
IMP_HASH = OUT_DIR / "imp_fusion_frozen.sha256"
ORIG_FROZEN = RESULTS / "fusion_frozen.joblib"
ORIG_HASH = RESULTS / "fusion_frozen.sha256"


def verify_checksums() -> None:
    for path, hpath in [(IMP_FROZEN, IMP_HASH), (ORIG_FROZEN, ORIG_HASH)]:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        want = hpath.read_text().strip()
        if digest != want:
            raise SystemExit(f"REFUSING TO RUN: {path.name} checksum mismatch "
                             f"(got {digest[:16]}..., want {want[:16]}...).")
        print(f"checksum OK: {path.name} {digest[:16]}...")


def load_frozen() -> tuple[dict, dict]:
    return joblib.load(IMP_FROZEN), joblib.load(ORIG_FROZEN)


# --- improved design ----------------------------------------------------------
def improved_signals(feat: pd.DataFrame, kitnet_raw: np.ndarray, imp: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s1 = benign_percentile(np.asarray(kitnet_raw, float), imp["kitnet_reference"])
    s2 = imp["s2_model"].predict_proba(feat[imp["s2_features"]])[:, 1]
    s3 = imp["s3_model"].predict_proba(feat[imp["s3_features"]])[:, 1]
    return s1, s2, s3


def improved_fused(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray, imp: dict) -> np.ndarray:
    c = imp["rule_params"]["logistic_coef"]
    b = imp["rule_params"]["logistic_intercept"]
    z = c[0] * s1 + c[1] * s2 + c[2] * s3 + b
    return 1.0 / (1.0 + np.exp(-z))   # == LogisticRegression.predict_proba[:, 1]


# --- original fusion_max (frozen 2-signal rule: KitNET pct vs original time-only) ---
def original_fusion_max(feat: pd.DataFrame, kitnet_raw: np.ndarray, orig: dict, time_tree) -> np.ndarray:
    ref = orig["kitnet_reference"]
    pct = benign_percentile(np.asarray(kitnet_raw, float), ref)
    tprob = time_tree.predict_proba(feat[list(time_tree.feature_names_in_)])[:, 1]
    return np.maximum(pct, tprob)
