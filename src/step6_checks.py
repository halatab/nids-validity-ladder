"""Shared physical-plausibility checks for flow-feature rows.

Both the generated adversarial rows and real CICIDS rows are passed through the
SAME functions here, so "does a real row pass?" and "does a generated row pass?"
mean exactly the same thing.

Each ordering check allows a tolerance, because CICFlowMeter (the tool that built
CICIDS2017) has small rounding quirks that make a few real rows break a strict
inequality. A row is flagged only when it breaks a rule by more than the tolerance,
i.e. by more than CICFlowMeter itself does on real traffic. Tolerances are chosen
from REAL data in step6d, never from the generated rows.
"""

import numpy as np
import pandas as pd

# Features that cannot be negative in reality.
NON_NEGATIVE = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
    "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "Average Packet Size",
]

# Ordering rules as (larger_should_be_at_least, smaller): larger >= smaller.
ORDERING_RULES = {
    "fwd_len_max_below_min": ("Fwd Packet Length Max", "Fwd Packet Length Min"),
    "bwd_len_max_below_min": ("Bwd Packet Length Max", "Bwd Packet Length Min"),
    "pkt_len_max_below_min": ("Max Packet Length", "Min Packet Length"),
    "duration_below_flow_iat_max": ("Flow Duration", "Flow IAT Max"),
    "duration_below_fwd_iat_total": ("Flow Duration", "Fwd IAT Total"),
    "duration_below_bwd_iat_total": ("Flow Duration", "Bwd IAT Total"),
    "idle_max_below_min": ("Idle Max", "Idle Min"),
    "active_max_below_min": ("Active Max", "Active Min"),
}

# Only these three ordering checks get a tolerance. Real CICFlowMeter output breaks
# them a few percent of the time (its timestamp/flow-timeout handling lets the IAT
# sums slightly exceed the flow duration), so a strict rule would wrongly flag real
# rows. The other checks are kept strict because real rows pass them ~100%.
TOLERANT_CHECKS = {
    "duration_below_flow_iat_max",
    "duration_below_fwd_iat_total",
    "duration_below_bwd_iat_total",
}

# Calibrated on real data in step6d: this is the strictest tolerance that still lets
# ~99.9% of real benign and real attack rows pass. Looser values change nothing (the
# real violations are a mass of sub-0.5% rounding quirks), so the smallest is used.
# rel = 0.5% of the flow duration, abs = 1000 microseconds (1 ms) for tiny flows.
DEFAULT_TOL = {"neg_tol": 0.0, "rel": 0.005, "abs": 1000.0}


def violation_masks(df: pd.DataFrame, tol: dict | None = None) -> dict[str, np.ndarray]:
    """Return a boolean mask per check: True where the row violates that rule.

    The relative/absolute tolerance is applied only to the duration checks in
    TOLERANT_CHECKS; every other check is evaluated strictly.
    """
    t = {**DEFAULT_TOL, **(tol or {})}
    masks: dict[str, np.ndarray] = {}

    neg = np.zeros(len(df), dtype=bool)
    for col in NON_NEGATIVE:
        neg |= df[col].to_numpy() < -t["neg_tol"]
    masks["any_negative_nonneg_feature"] = neg

    for name, (larger, smaller) in ORDERING_RULES.items():
        big = df[larger].to_numpy()
        small = df[smaller].to_numpy()
        rel, abs_tol = (t["rel"], t["abs"]) if name in TOLERANT_CHECKS else (0.0, 0.0)
        masks[name] = small > big + rel * np.abs(big) + abs_tol
    return masks


def any_violation(df: pd.DataFrame, tol: dict | None = None) -> np.ndarray:
    out = np.zeros(len(df), dtype=bool)
    for mask in violation_masks(df, tol).values():
        out |= mask
    return out


def report(df: pd.DataFrame, tol: dict | None = None) -> pd.DataFrame:
    masks = violation_masks(df, tol)
    rows = {name: int(mask.sum()) for name, mask in masks.items()}
    rows["ANY_check_failed"] = int(any_violation(df, tol).sum())
    out = pd.DataFrame({"rows_failing": rows})
    out["pct"] = (out["rows_failing"] / len(df) * 100).round(3)
    return out
