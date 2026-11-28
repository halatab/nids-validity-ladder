"""Stage B9 (V): a validity-respecting attacker. Enforce the TCP-window rule INSIDE the
search so the -1 sentinel is unavailable to TCP flows with packets. VALIDATION ONLY; prefix
impV_; reads no test split; modifies nothing existing (the rule lives in this module).

Rule: for a flow with TCP evidence (any of 6 flag counts > 0) and packets in a direction,
that direction's Init_Win_bytes must lie in the benign-TCP range [tcp_lo, tcp_hi] (>= 0);
UDP-like flows (no TCP evidence) keep the -1 option.
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from step3b_timing_classifier import N_BENIGN_TRAIN, RANDOM_STATE, TREE_MAX_DEPTH
from step6_checks import any_violation

from imp_common import OUT_DIR, SEED, feature_columns, read_split
import impR_relaxed as R
import impS_regression as S
from impT_adaptive import fused_with, paired_boot

warnings.filterwarnings("ignore")

BUDGETS = (0.0, 3.0)
WF, WB = "Init_Win_bytes_forward", "Init_Win_bytes_backward"
PF, PB = "Total Fwd Packets", "Total Backward Packets"
TCP_FLAGS = ["SYN Flag Count", "FIN Flag Count", "RST Flag Count",
             "PSH Flag Count", "ACK Flag Count", "URG Flag Count"]
WINDOWS_LOCAL = [WF, WB]


def tcp_evidence(arr, I):
    return (arr[:, [I[f] for f in TCP_FLAGS]] > 0).any(axis=1)


def per_row_window_bounds(arr, I, tcp_lo, tcp_hi, benign_lo, benign_hi):
    """(N,2) lo/hi window bounds per row: TCP+packets -> [tcp_lo,tcp_hi], else [benign_lo,benign_hi]."""
    tcp = tcp_evidence(arr, I)
    lo = np.zeros((len(arr), 2)); hi = np.zeros((len(arr), 2))
    for k, pcol in ((0, PF), (1, PB)):
        use = tcp & (arr[:, I[pcol]] > 0)
        lo[:, k] = np.where(use, tcp_lo[k], benign_lo[k])
        hi[:, k] = np.where(use, tcp_hi[k], benign_hi[k])
    return lo, hi


class RuleFullRelaxedBuilder(S.FullRelaxedBuilder):
    """FullRelaxedBuilder with per-row window bounds enforcing the TCP-window rule."""

    def __init__(self, *a, win_lo_row=None, win_hi_row=None, **k):
        self._wlo_row = win_lo_row; self._whi_row = win_hi_row
        super().__init__(*a, **k)

    def init_D(self):
        D = np.zeros((self.n, 47))
        D[:, :43] = self.seed_mod_n
        D[:, 43:45] = 0.0
        for k, w in enumerate(WINDOWS_LOCAL):
            lo = self._wlo_row[:, k]; hi = self._whi_row[:, k]
            span = np.where(hi > lo, hi - lo, 1.0)
            orig = np.clip(self.base[:, self.I[w]], lo, hi)
            D[:, 45 + k] = np.clip((orig - lo) / span, 0, 1)
        return D

    def build(self, D, budget):
        I = self.I
        r = self.base.copy()
        r[:, self.mod_j] = D[:, :43] * self.span_m + self.lo_m
        new_fwd = self.o_fwd_b * (1 + D[:, 43] * budget)
        new_bwd = self.o_bwd_b * (1 + D[:, 44] * budget)
        r[:, I["Total Length of Fwd Packets"]] = new_fwd; r[:, I["Subflow Fwd Bytes"]] = new_fwd
        r[:, I["Total Length of Bwd Packets"]] = new_bwd; r[:, I["Subflow Bwd Bytes"]] = new_bwd
        for k, w in enumerate(WINDOWS_LOCAL):
            lo = self._wlo_row[:, k]; hi = self._whi_row[:, k]
            r[:, I[w]] = lo + D[:, 45 + k] * (hi - lo)
        return R.repair_np(r, I)


def rule_violation(arr, I, tcp_lo, tcp_hi):
    tcp = tcp_evidence(arr, I)
    v = np.zeros(len(arr), bool)
    for k, (wcol, pcol) in enumerate(((WF, PF), (WB, PB))):
        bad = tcp & (arr[:, I[pcol]] > 0) & ((arr[:, I[wcol]] < tcp_lo[k]) | (arr[:, I[wcol]] > tcp_hi[k]))
        v |= bad
    return v
