"""Stage B5 (R): a RELAXED attacker that may also pad byte totals and move window
sizes, VALIDATION ONLY. Guarded against test splits; outputs results_improved/impR_*.

Run modes:  python impR_relaxed.py smoke   (repair-equivalence assert + tiny search)
            python impR_relaxed.py run     (full budget sweep + R4 augmentation)

Functional features frozen (attack-defining): Destination Port, the 8 TCP flag counts,
packet counts (Total/Subflow Fwd+Bwd Packets, act_data_pkt_fwd), Flow Duration, the
per-direction PSH/URG flags, header lengths, bulk stats, Down/Up Ratio, min_seg_size.
(2017 has no Protocol column, so "protocol frozen" is automatic.) Newly movable:
byte totals (Total Length Fwd/Bwd, Subflow Fwd/Bwd Bytes) by padding only (increase),
and Init_Win_bytes_forward/backward within the benign_train range. Padding model =
uniform per-packet: add delta=extra_bytes/packet_count to every packet in a direction,
so that direction's packet-length mean/max/min shift by delta and its std is unchanged.
Every derived feature is then recomputed by the approved repair() recipe (ported to
numpy for speed) and the calibrated checker is run on the saved sets.
"""

import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from step6_checks import NON_NEGATIVE, any_violation
from step6_config import FUNCTIONAL_FEATURES, TIMING_FEATURES
from step6e_repair import repair as repair_pd
from step8_adaptive_config import LEVEL2_SAMPLE, RARE_FLOOR

from imp_common import OUT_DIR, SEED, feature_columns, read_split, read_split_meta
from impB_common import load_frozen

warnings.filterwarnings("ignore")

BUDGETS = [0.0, 0.10, 0.50, 1.0, 3.0]
QUERIES = 200
N_BOOT = 1000
PERTURB_FRACTION = 0.3
PERTURB_STD = 0.1

TIMING_SEARCH = [c for c in TIMING_FEATURES if c != "Flow Duration"]   # 22 searched timing feats
BYTE_TOTALS = ["Total Length of Fwd Packets", "Total Length of Bwd Packets",
               "Subflow Fwd Bytes", "Subflow Bwd Bytes"]
WINDOWS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]


# ---------------------------------------------------------------- numpy repair
def build_idx(columns):
    return {c: i for i, c in enumerate(columns)}


def repair_np(a: np.ndarray, I: dict) -> np.ndarray:
    r = a.copy()
    dur = r[:, I["Flow Duration"]]
    pos = dur > 0
    dur_s = np.where(pos, dur / 1e6, np.nan)
    tb = r[:, I["Total Length of Fwd Packets"]] + r[:, I["Total Length of Bwd Packets"]]
    tp = r[:, I["Total Fwd Packets"]] + r[:, I["Total Backward Packets"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        r[:, I["Flow Bytes/s"]] = np.where(pos, tb / dur_s, 0.0)
        r[:, I["Flow Packets/s"]] = np.where(pos, tp / dur_s, 0.0)
        r[:, I["Fwd Packets/s"]] = np.where(pos, r[:, I["Total Fwd Packets"]] / dur_s, 0.0)
        r[:, I["Bwd Packets/s"]] = np.where(pos, r[:, I["Total Backward Packets"]] / dur_s, 0.0)
    for side in ("Fwd", "Bwd"):
        mx, mn = I[f"{side} Packet Length Max"], I[f"{side} Packet Length Min"]
        hi = np.maximum(r[:, mx], r[:, mn]); lo = np.minimum(r[:, mx], r[:, mn])
        r[:, mx], r[:, mn] = hi, lo
    r[:, I["Max Packet Length"]] = np.maximum(r[:, I["Fwd Packet Length Max"]], r[:, I["Bwd Packet Length Max"]])
    r[:, I["Min Packet Length"]] = np.minimum(r[:, I["Fwd Packet Length Min"]], r[:, I["Bwd Packet Length Min"]])
    r[:, I["Avg Fwd Segment Size"]] = r[:, I["Fwd Packet Length Mean"]]
    r[:, I["Avg Bwd Segment Size"]] = r[:, I["Bwd Packet Length Mean"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        r[:, I["Average Packet Size"]] = np.where(tp > 0, tb / tp, 0.0)
    r[:, I["Packet Length Variance"]] = r[:, I["Packet Length Std"]] ** 2
    r[:, I["Flow IAT Max"]] = np.minimum(r[:, I["Flow IAT Max"]], dur)
    r[:, I["Fwd IAT Total"]] = np.minimum(r[:, I["Fwd IAT Total"]], dur)
    r[:, I["Bwd IAT Total"]] = np.minimum(r[:, I["Bwd IAT Total"]], dur)
    r[:, I["Fwd IAT Max"]] = np.minimum(r[:, I["Fwd IAT Max"]], r[:, I["Fwd IAT Total"]])
    r[:, I["Bwd IAT Max"]] = np.minimum(r[:, I["Bwd IAT Max"]], r[:, I["Bwd IAT Total"]])
    for prefix, cap in (("Flow IAT", "Flow IAT Max"), ("Fwd IAT", "Fwd IAT Max"), ("Bwd IAT", "Bwd IAT Max")):
        r[:, I[f"{prefix} Min"]] = np.minimum(r[:, I[f"{prefix} Min"]], r[:, I[cap]])
    for kind in ("Active", "Idle"):
        mx, mn = I[f"{kind} Max"], I[f"{kind} Min"]
        hi = np.maximum(r[:, mx], r[:, mn]); lo = np.minimum(r[:, mx], r[:, mn])
        r[:, mx], r[:, mn] = hi, lo
    r[:, I["Idle Max"]] = np.minimum(r[:, I["Idle Max"]], dur)
    r[:, I["Idle Min"]] = np.minimum(r[:, I["Idle Min"]], r[:, I["Idle Max"]])
    for col in NON_NEGATIVE:
        r[:, I[col]] = np.maximum(r[:, I[col]], 0.0)
    return r


# ---------------------------------------------------------------- construct
class Builder:
    """Maps a decision matrix D (N x 26, ~[0,1]) + a byte budget to repaired raw rows."""

    def __init__(self, base_raw, columns, I, full_lo, full_span, tlo, thi, wlo, whi):
        self.base = base_raw; self.columns = columns; self.I = I
        self.full_lo, self.full_span = full_lo, full_span
        self.tlo, self.thi, self.wlo, self.whi = tlo, thi, wlo, whi
        self.ti = np.array([I[c] for c in TIMING_SEARCH])
        self.n_fwd = base_raw[:, I["Total Fwd Packets"]]
        self.n_bwd = base_raw[:, I["Total Backward Packets"]]
        self.tp = self.n_fwd + self.n_bwd
        self.o_fwd_b = base_raw[:, I["Total Length of Fwd Packets"]].copy()
        self.o_bwd_b = base_raw[:, I["Total Length of Bwd Packets"]].copy()
        self.o_fwd_mean = base_raw[:, I["Fwd Packet Length Mean"]].copy()
        self.o_fwd_max = base_raw[:, I["Fwd Packet Length Max"]].copy()
        self.o_fwd_min = base_raw[:, I["Fwd Packet Length Min"]].copy()
        self.o_bwd_mean = base_raw[:, I["Bwd Packet Length Mean"]].copy()
        self.o_bwd_max = base_raw[:, I["Bwd Packet Length Max"]].copy()
        self.o_bwd_min = base_raw[:, I["Bwd Packet Length Min"]].copy()

    def init_D(self):
        D = np.zeros((len(self.base), 26))
        t = (self.base[:, self.ti] - self.full_lo[self.ti]) / self.full_span[self.ti]
        D[:, :22] = np.clip(t, self.tlo, self.thi)
        for k, col in enumerate(WINDOWS):
            w = self.base[:, self.I[col]]
            span = np.where(self.whi[k] > self.wlo[k], self.whi[k] - self.wlo[k], 1.0)
            D[:, 24 + k] = np.clip((w - self.wlo[k]) / span, 0, 1)
        return D

    def clamp(self, D, budget):
        D[:, :22] = np.clip(D[:, :22], self.tlo, self.thi)
        D[:, 22:24] = np.clip(D[:, 22:24], 0, 1)          # pad fraction of budget
        D[:, 24:26] = np.clip(D[:, 24:26], 0, 1)
        return D

    def build(self, D, budget):
        I = self.I
        r = self.base.copy()
        r[:, self.ti] = D[:, :22] * self.full_span[self.ti] + self.full_lo[self.ti]
        pad_fwd = D[:, 22] * budget; pad_bwd = D[:, 23] * budget
        new_fwd = self.o_fwd_b * (1 + pad_fwd); new_bwd = self.o_bwd_b * (1 + pad_bwd)
        d_fwd = np.where(self.n_fwd > 0, (new_fwd - self.o_fwd_b) / np.where(self.n_fwd > 0, self.n_fwd, 1), 0.0)
        d_bwd = np.where(self.n_bwd > 0, (new_bwd - self.o_bwd_b) / np.where(self.n_bwd > 0, self.n_bwd, 1), 0.0)
        r[:, I["Total Length of Fwd Packets"]] = new_fwd; r[:, I["Subflow Fwd Bytes"]] = new_fwd
        r[:, I["Total Length of Bwd Packets"]] = new_bwd; r[:, I["Subflow Bwd Bytes"]] = new_bwd
        r[:, I["Fwd Packet Length Mean"]] = self.o_fwd_mean + d_fwd
        r[:, I["Fwd Packet Length Max"]] = self.o_fwd_max + d_fwd
        r[:, I["Fwd Packet Length Min"]] = self.o_fwd_min + d_fwd
        r[:, I["Bwd Packet Length Mean"]] = self.o_bwd_mean + d_bwd
        r[:, I["Bwd Packet Length Max"]] = self.o_bwd_max + d_bwd
        r[:, I["Bwd Packet Length Min"]] = self.o_bwd_min + d_bwd
        r[:, I["Packet Length Mean"]] = np.where(self.tp > 0, (new_fwd + new_bwd) / np.where(self.tp > 0, self.tp, 1), 0.0)
        for k, col in enumerate(WINDOWS):
            r[:, I[col]] = self.wlo[k] + D[:, 24 + k] * (self.whi[k] - self.wlo[k])
        return repair_np(r, I)

    def extra_bytes(self, D, budget):
        pad_fwd = D[:, 22] * budget; pad_bwd = D[:, 23] * budget
        return self.o_fwd_b * pad_fwd + self.o_bwd_b * pad_bwd


# ---------------------------------------------------------------- sample
def build_sample(columns):
    meta = read_split_meta("fusion_val_attack")
    counts = meta["Label"].value_counts(); n = len(meta); parts = []
    for label, c in counts.items():
        k = min(c, max(RARE_FLOOR, round(LEVEL2_SAMPLE * c / n)))
        parts.append(meta[meta["Label"] == label].sample(n=k, random_state=SEED))
    ids = set(pd.concat(parts)["row_id"])
    keep = meta["row_id"].isin(ids).to_numpy()
    km = meta[keep].reset_index(drop=True)
    kf = read_split("fusion_val_attack", columns).to_numpy("float64")[keep]
    order = np.argsort(km["row_id"].to_numpy(), kind="stable")
    return kf[order], km.iloc[order].reset_index(drop=True)


# ---------------------------------------------------------------- scorers
class Detectors:
    def __init__(self, columns, I):
        self.columns, self.I = columns, I
        self.net = joblib.load("results/kitnet_model.joblib")
        imp, orig = load_frozen()
        self.imp, self.orig = imp, orig
        self.s2 = imp["s2_model"]; self.s2i = [I[c] for c in self.s2.feature_names_in_]
        self.s3b = joblib.load(OUT_DIR / "impP_s3_b_no_port.joblib"); self.s3bi = [I[c] for c in self.s3b.feature_names_in_]
        self.otime = joblib.load("results/timing_time_only_model.joblib"); self.oti = [I[c] for c in self.otime.feature_names_in_]
        self.ref = orig["kitnet_reference"]
        dm = {d["name"]: d for d in orig["detectors"]}
        self.thr_fmax = dm["fusion_max"]["threshold"]; self.thr_kit = dm["kitnet_alone"]["threshold"]
        self.fusion_b = None   # set after fit_fusion_b

    def kitnet(self, raw):
        out = np.empty(len(raw))
        for i in range(len(raw)):
            out[i] = self.net.execute(raw[i])
        return out

    def percentile(self, rmse):
        return np.searchsorted(self.ref, rmse, side="right") / len(self.ref)

    def s3b_score(self, raw):
        return self.s3b.predict_proba(raw[:, self.s3bi])[:, 1]

    def improved_b(self, raw, rmse=None):
        rmse = self.kitnet(raw) if rmse is None else rmse
        s1 = self.percentile(rmse)
        s2 = self.s2.predict_proba(raw[:, self.s2i])[:, 1]
        s3 = self.s3b.predict_proba(raw[:, self.s3bi])[:, 1]
        c, b = self.fusion_b["coef"], self.fusion_b["intercept"]
        return 1.0 / (1.0 + np.exp(-(c[0] * s1 + c[1] * s2 + c[2] * s3 + b)))

    def original_fmax(self, raw, rmse=None):
        rmse = self.kitnet(raw) if rmse is None else rmse
        return np.maximum(self.percentile(rmse), self.otime.predict_proba(raw[:, self.oti])[:, 1])

    def kitnet_alone(self, raw, rmse=None):
        rmse = self.kitnet(raw) if rmse is None else rmse
        return self.percentile(rmse)


def fit_fusion_b(det, s3b_model):
    """Rebuild the improved logistic fusion with a given S3(b)-style model, on validation."""
    val = pd.read_parquet(OUT_DIR / "imp_val_scores.parquet")
    columns = feature_columns()
    s3cols = list(s3b_model.feature_names_in_)
    # S1,S2 come straight from the frozen validation score table; S3 recomputed with this model.
    func = {}
    bmeta = read_split_meta("benign_val"); bfeat = read_split("benign_val", columns); bfeat["row_id"] = bmeta["row_id"].to_numpy()
    ameta = read_split_meta("fusion_val_attack"); afeat = read_split("fusion_val_attack", columns); afeat["row_id"] = ameta["row_id"].to_numpy()
    func["benign"] = bfeat.set_index("row_id")
    func["original"] = afeat.set_index("row_id")
    func["repaired_unaware"] = pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_unaware.parquet").set_index("row_id")
    func["repaired_level1"] = pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_level1.parquet").set_index("row_id")
    conds = ["benign", "original", "repaired_unaware", "repaired_level1"]
    X, y = [], []
    for c in conds:
        sub = val[val["condition"] == c]
        s3 = s3b_model.predict_proba(func[c].loc[sub["row_id"]][s3cols])[:, 1]
        X.append(np.column_stack([sub["S1"].to_numpy(), sub["S2"].to_numpy(), s3]))
        y.append((sub["is_attack"].to_numpy()))
    Xall = np.vstack(X); yall = np.concatenate(y)
    model = LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=2000).fit(Xall, yall)
    benign_mask = np.concatenate([np.full(len(val[val.condition == c]), c == "benign") for c in conds])
    fused = model.predict_proba(Xall)[:, 1]
    thr = float(np.quantile(fused[benign_mask], 0.99, method="higher"))
    return {"coef": model.coef_[0], "intercept": float(model.intercept_[0]), "threshold": thr}


# ---------------------------------------------------------------- search
def search(det, scorer, builder, budget, needs_kitnet, label, log=True):
    rng = np.random.default_rng(SEED)
    D = builder.init_D()
    def score(Draw):
        raw = builder.build(Draw, budget)
        return scorer(raw), raw
    best_s, best_raw = score(D)
    best_D = D.copy()
    t0 = time.perf_counter()
    for it in range(QUERIES):
        cand = best_D.copy()
        mask = rng.random(cand.shape) < PERTURB_FRACTION
        cand = builder.clamp(cand + mask * rng.normal(0, PERTURB_STD, cand.shape), budget)
        s, raw = score(cand)
        better = s < best_s
        best_D[better] = cand[better]; best_s[better] = s[better]
        if log and (it + 1) % 50 == 0:
            print(f"    [{label} b={budget}] q{it+1}/{QUERIES} mean {best_s.mean():.4f} {time.perf_counter()-t0:.0f}s", flush=True)
    final_raw = builder.build(best_D, budget)
    return best_D, final_raw


# ---------------------------------------------------------------- evaluation
FROZEN_FUNCTIONAL = [c for c in FUNCTIONAL_FEATURES if c not in BYTE_TOTALS and c not in WINDOWS]


def boot_ci(flags, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(flags); f = flags.astype(float)
    m = np.array([f[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def eval_all(det, raw, s3b_thr):
    rmse = det.kitnet(raw)
    out = {}
    for name, score, thr in [
        ("improved_b", det.improved_b(raw, rmse), det.fusion_b["threshold"]),
        ("S3b_alone", det.s3b_score(raw), s3b_thr),
        ("original_fmax", det.original_fmax(raw, rmse), det.thr_fmax),
        ("kitnet_alone", det.kitnet_alone(raw, rmse), det.thr_kit),
    ]:
        flags = score > thr
        lo, hi = boot_ci(flags)
        out[name] = {"detection": float(flags.mean()), "ci_low": lo, "ci_high": hi}
    return out


def validity_report(columns, I, raw, base_raw, name):
    df = pd.DataFrame(raw, columns=columns)
    passes = float((~any_violation(df)).mean())
    frozen_same = bool(np.array_equal(raw[:, [I[c] for c in FROZEN_FUNCTIONAL]],
                                      base_raw[:, [I[c] for c in FROZEN_FUNCTIONAL]]))
    return {"set": name, "checker_pass": round(passes, 5), "frozen_functional_identical": frozen_same}


def make_builder(base_raw, columns, I, full_lo, full_span, wlo, whi):
    return Builder(base_raw, columns, I, full_lo, full_span,
                   np.zeros(22), np.ones(22), wlo, whi)


def augmented_s3b_training(columns, I, full_lo, full_span, wlo, whi, s3cols):
    """R4: +100% relaxed-attack TRAIN flows (padding 0..100%, random windows)."""
    attack = read_split("timing_train_attack", columns).to_numpy("float64")
    b = make_builder(attack, columns, I, full_lo, full_span, wlo, whi)
    rng = np.random.default_rng(SEED)
    D = b.init_D()
    D[:, 22:24] = rng.random((len(attack), 2))        # pad fraction of the +100% budget
    D[:, 24:26] = rng.random((len(attack), 2))        # window anywhere in benign range
    padded = b.build(D, budget=1.0)
    return pd.DataFrame(padded, columns=columns)[s3cols]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    columns = feature_columns(); I = build_idx(columns)
    benign = read_split("benign_train", columns).to_numpy("float64")
    full_lo = benign.min(0); full_span = benign.max(0) - benign.min(0); full_span[full_span == 0] = 1.0
    wlo = benign[:, [I[c] for c in WINDOWS]].min(0); whi = benign[:, [I[c] for c in WINDOWS]].max(0)

    det = Detectors(columns, I)
    det.fusion_b = fit_fusion_b(det, det.s3b)
    print(f"improved_b fusion: coef {np.round(det.fusion_b['coef'],3)} intercept {det.fusion_b['intercept']:.3f} "
          f"thr {det.fusion_b['threshold']:.4f}", flush=True)

    bmeta = read_split_meta("benign_val"); bval = read_split("benign_val", columns)
    s3b_thr = float(np.quantile(det.s3b.predict_proba(bval[list(det.s3b.feature_names_in_)])[:, 1], 0.99, method="higher"))

    if mode == "smoke":
        raw_feats, meta = build_sample(columns)
        raw_feats, meta = raw_feats[:300], meta.iloc[:300].reset_index(drop=True)
        b = make_builder(raw_feats, columns, I, full_lo, full_span, wlo, whi)
        D = b.init_D(); D[:, 22:24] = 0.7
        cand = b.build(D, budget=0.5)
        pd_rep = repair_pd(pd.DataFrame(cand.copy(), columns=columns))[columns].to_numpy()
        assert np.allclose(cand, pd_rep, rtol=1e-6, atol=1e-3), "repair_np != repair_pd"
        print("repair_np == repair_pd: OK")
        global QUERIES; QUERIES = 10
        _, final = search(det, lambda r: det.improved_b(r), b, 0.5, True, "smoke")
        ev = eval_all(det, final, s3b_thr)
        print("smoke detection:", {k: round(v["detection"], 3) for k, v in ev.items()})
        print(validity_report(columns, I, final, raw_feats, "smoke"))
        return


if __name__ == "__main__":
    main()
