"""Stage N1 module: extended validity repair + checker with the cross-feature rules M2 found
missing. VALIDATION ONLY. Keeps the attacker's chosen extremes (min/max) and packet counts as
authoritative; PROJECTS the dependent central moments (mean, std, totals, subflow, header) onto
the feasible set. Rejects only the physically impossible (count<1, total_packets<2).

Rules:
 (a) Total Length {Fwd,Bwd} = mean x count            (total is dependent)
 (b) packet-length mean in [min,max] per direction    (mean projected into extremes)
 (c) packet-length std <= Popoviciu bound sqrt((max-mean)(mean-min) * N/(N-1))  (std clamped)
 (d) IAT mean in [min,max] (flow,fwd,bwd); Fwd/Bwd IAT Total = mean x (count-1), <= duration
 (e) subflow pkts<=count, subflow bytes=total; Active/Idle mean in [min,max], max<=duration
 (f) Fwd Header Length >= min_seg + 20*(Nf-1); Bwd >= 20*Nb; min_seg>=20 (mult of 4)
"""
import numpy as np
import impR_relaxed as R
import impV_validity as V
from step6_checks import NON_NEGATIVE

TOL_REL = 0.10; TOL_ABS = 1.0


def _pop_std_max(mn, mx, me, N):
    var = np.clip((mx - me) * (me - mn), 0.0, None) * np.where(N > 1, N / np.maximum(N - 1, 1), 0.0)
    return np.sqrt(np.clip(var, 0.0, None))


def repair_ext(r0, I):
    """Apply base repair then the cross-feature projections. Returns repaired copy."""
    r = R.repair_np(r0, I)
    Nf = r[:, I["Total Fwd Packets"]]; Nb = r[:, I["Total Backward Packets"]]; Nt = Nf + Nb
    dur = r[:, I["Flow Duration"]]
    # (b) mean projected into [min,max]; (c) std <= Popoviciu; (a) total = mean x count
    for side, Ncnt in (("Fwd", Nf), ("Bwd", Nb)):
        mn = r[:, I[f"{side} Packet Length Min"]]; mx = r[:, I[f"{side} Packet Length Max"]]
        me = np.clip(r[:, I[f"{side} Packet Length Mean"]], mn, mx)
        r[:, I[f"{side} Packet Length Mean"]] = me
        r[:, I[f"{side} Packet Length Std"]] = np.minimum(r[:, I[f"{side} Packet Length Std"]], _pop_std_max(mn, mx, me, Ncnt))
    r[:, I["Total Length of Fwd Packets"]] = r[:, I["Fwd Packet Length Mean"]] * Nf
    r[:, I["Total Length of Bwd Packets"]] = r[:, I["Bwd Packet Length Mean"]] * Nb
    r[:, I["Avg Fwd Segment Size"]] = r[:, I["Fwd Packet Length Mean"]]
    r[:, I["Avg Bwd Segment Size"]] = r[:, I["Bwd Packet Length Mean"]]
    # (e) subflow: bytes follow totals (sfCount=1); packets <= counts
    r[:, I["Subflow Fwd Bytes"]] = r[:, I["Total Length of Fwd Packets"]]
    r[:, I["Subflow Bwd Bytes"]] = r[:, I["Total Length of Bwd Packets"]]
    r[:, I["Subflow Fwd Packets"]] = np.minimum(r[:, I["Subflow Fwd Packets"]], Nf)
    r[:, I["Subflow Bwd Packets"]] = np.minimum(r[:, I["Subflow Bwd Packets"]], Nb)
    # flow-level packet length stats consistent with per-direction
    r[:, I["Max Packet Length"]] = np.maximum(r[:, I["Fwd Packet Length Max"]], r[:, I["Bwd Packet Length Max"]])
    r[:, I["Min Packet Length"]] = np.minimum(r[:, I["Fwd Packet Length Min"]],
                                              np.where(Nb > 0, r[:, I["Bwd Packet Length Min"]], r[:, I["Fwd Packet Length Min"]]))
    tb = r[:, I["Total Length of Fwd Packets"]] + r[:, I["Total Length of Bwd Packets"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        r[:, I["Average Packet Size"]] = np.where(Nt > 0, tb / np.maximum(Nt, 1), 0.0)
        plmean = np.where(Nt > 0, tb / np.maximum(Nt, 1), 0.0)
    plmean = np.clip(plmean, r[:, I["Min Packet Length"]], r[:, I["Max Packet Length"]])
    r[:, I["Packet Length Mean"]] = plmean
    r[:, I["Packet Length Std"]] = np.minimum(r[:, I["Packet Length Std"]],
                                              _pop_std_max(r[:, I["Min Packet Length"]], r[:, I["Max Packet Length"]], plmean, np.maximum(Nt, 1)))
    r[:, I["Packet Length Variance"]] = r[:, I["Packet Length Std"]] ** 2
    # (d) IAT mean in [min,max]; totals = mean x (count-1), capped at duration
    for pfx, Ncnt in (("Flow IAT", Nt), ("Fwd IAT", Nf), ("Bwd IAT", Nb)):
        mn = r[:, I[f"{pfx} Min"]]; mx = np.minimum(r[:, I[f"{pfx} Max"]], dur)
        mx = np.maximum(mx, mn)
        me = np.clip(r[:, I[f"{pfx} Mean"]], mn, mx)
        r[:, I[f"{pfx} Max"]] = mx; r[:, I[f"{pfx} Mean"]] = me
        r[:, I[f"{pfx} Min"]] = np.minimum(mn, mx)
    r[:, I["Fwd IAT Total"]] = np.minimum(r[:, I["Fwd IAT Mean"]] * np.maximum(Nf - 1, 0), dur)
    r[:, I["Bwd IAT Total"]] = np.minimum(r[:, I["Bwd IAT Mean"]] * np.maximum(Nb - 1, 0), dur)
    # (e) Active/Idle mean in [min,max], max <= duration
    for kind in ("Active", "Idle"):
        mn = r[:, I[f"{kind} Min"]]; mx = np.minimum(r[:, I[f"{kind} Max"]], dur); mx = np.maximum(mx, mn)
        me = np.clip(r[:, I[f"{kind} Mean"]], mn, mx)
        r[:, I[f"{kind} Max"]] = mx; r[:, I[f"{kind} Mean"]] = me; r[:, I[f"{kind} Min"]] = np.minimum(mn, mx)
    # (f) header floor
    ms = np.maximum(20.0, np.floor(r[:, I["min_seg_size_forward"]] / 4.0) * 4.0)
    r[:, I["min_seg_size_forward"]] = ms
    r[:, I["Fwd Header Length"]] = np.maximum(r[:, I["Fwd Header Length"]], ms + 20.0 * np.maximum(Nf - 1, 0))
    r[:, I["Bwd Header Length"]] = np.maximum(r[:, I["Bwd Header Length"]], 20.0 * np.maximum(Nb, 0))
    # recompute rates from projected totals/counts
    pos = dur > 0; dur_s = np.where(pos, dur / 1e6, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[:, I["Flow Bytes/s"]] = np.where(pos, tb / dur_s, 0.0)
        r[:, I["Flow Packets/s"]] = np.where(pos, Nt / dur_s, 0.0)
        r[:, I["Fwd Packets/s"]] = np.where(pos, Nf / dur_s, 0.0)
        r[:, I["Bwd Packets/s"]] = np.where(pos, Nb / dur_s, 0.0)
    for col in NON_NEGATIVE:
        r[:, I[col]] = np.maximum(r[:, I[col]], 0.0)
    return r


def ext_violation_masks(a, I):
    """Per-rule boolean masks (True = violates), for before/after reporting. tol = 10%*|val|+1."""
    Nf = a[:, I["Total Fwd Packets"]]; Nb = a[:, I["Total Backward Packets"]]; Nt = Nf + Nb
    dur = a[:, I["Flow Duration"]]
    def tol(v): return TOL_REL * np.abs(v) + TOL_ABS
    m = {}
    for side, N in (("Fwd", Nf), ("Bwd", Nb)):
        tl = a[:, I[f"Total Length of {side} Packets"]]; me = a[:, I[f"{side} Packet Length Mean"]]
        mn = a[:, I[f"{side} Packet Length Min"]]; mx = a[:, I[f"{side} Packet Length Max"]]; sd = a[:, I[f"{side} Packet Length Std"]]
        m[f"a_totlen_{side.lower()}=mean*count"] = (N >= 1) & (np.abs(tl - me * N) > tol(tl))
        m[f"b_mean_in_minmax_{side.lower()}"] = (N >= 1) & ((me < mn - TOL_ABS) | (me > mx + TOL_ABS))
        m[f"c_std_bound_{side.lower()}"] = (N >= 2) & (sd > _pop_std_max(mn, mx, np.clip(me, mn, mx), N) + 1.0)
    for pfx, N in (("Flow IAT", Nt), ("Fwd IAT", Nf), ("Bwd IAT", Nb)):
        mn = a[:, I[f"{pfx} Min"]]; mx = a[:, I[f"{pfx} Max"]]; me = a[:, I[f"{pfx} Mean"]]
        m[f"d_iatmean_in_minmax_{pfx.split()[0].lower()}"] = (N >= 2) & ((me < mn - TOL_ABS) | (me > mx + TOL_ABS))
    m["d_fwd_iat_total<=dur"] = a[:, I["Fwd IAT Total"]] > dur + tol(dur)
    m["d_bwd_iat_total<=dur"] = a[:, I["Bwd IAT Total"]] > dur + tol(dur)
    m["e_subflow_fwd_pkts<=Nf"] = a[:, I["Subflow Fwd Packets"]] > Nf + 0.5
    m["e_subflow_bwd_pkts<=Nb"] = a[:, I["Subflow Bwd Packets"]] > Nb + 0.5
    m["e_active_mean_in_minmax"] = (a[:, I["Active Mean"]] < a[:, I["Active Min"]] - TOL_ABS) | (a[:, I["Active Mean"]] > a[:, I["Active Max"]] + TOL_ABS)
    m["e_idle_mean_in_minmax"] = (a[:, I["Idle Mean"]] < a[:, I["Idle Min"]] - TOL_ABS) | (a[:, I["Idle Mean"]] > a[:, I["Idle Max"]] + TOL_ABS)
    ms = np.maximum(20.0, np.floor(a[:, I["min_seg_size_forward"]] / 4.0) * 4.0)
    m["f_fwd_header_floor"] = (Nf >= 1) & (a[:, I["Fwd Header Length"]] < ms + 20.0 * np.maximum(Nf - 1, 0) - 0.5)
    m["f_bwd_header_floor"] = (Nb >= 1) & (a[:, I["Bwd Header Length"]] < 20.0 * Nb - 0.5)
    return m


def unrepairable(a, I):
    Nf = a[:, I["Total Fwd Packets"]]; Nb = a[:, I["Total Backward Packets"]]
    return (Nf < 1) | (Nf + Nb < 2) | (a[:, I["Flow Duration"]] < 0)


class ExtBuilder(V.RuleFullRelaxedBuilder):
    """Relaxed+window-rule builder, but with the EXTENDED cross-feature repair in the loop."""
    def build(self, D, budget):
        I = self.I
        r = self.base.copy()
        r[:, self.mod_j] = D[:, :43] * self.span_m + self.lo_m
        new_fwd = self.o_fwd_b * (1 + D[:, 43] * budget)
        new_bwd = self.o_bwd_b * (1 + D[:, 44] * budget)
        r[:, I["Total Length of Fwd Packets"]] = new_fwd; r[:, I["Subflow Fwd Bytes"]] = new_fwd
        r[:, I["Total Length of Bwd Packets"]] = new_bwd; r[:, I["Subflow Bwd Bytes"]] = new_bwd
        for k, w in enumerate(V.WINDOWS_LOCAL):
            lo = self._wlo_row[:, k]; hi = self._whi_row[:, k]
            r[:, I[w]] = lo + D[:, 45 + k] * (hi - lo)
        return repair_ext(r, I)
