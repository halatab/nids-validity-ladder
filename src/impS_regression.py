"""Stage B6 (S): regression + attribution for the relaxed-attack code, VALIDATION ONLY.

Reuses impR_relaxed's Builder/Detectors/search/eval so the regression exercises the
SAME code path. No test split is ever read (imp_common guards it); frozen files are
untouched; all outputs are results_improved/ with prefix impS_.

Modes:
  s1    S1 regression gate: freeze byte totals AND window sizes (= Stage B attacker,
        modifiable-only), dedicated search per detector, compare to Stage B targets.
  rest  S2-S6 (run ONLY after S1 reproduces).
"""

import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.tree import DecisionTreeClassifier

from step3b_timing_classifier import N_BENIGN_TRAIN, RANDOM_STATE, TREE_MAX_DEPTH
from step6_config import FUNCTIONAL_FEATURES
from step6_checks import any_violation
from step6b_train_gan import Generator
from step8_adaptive_config import ADAPTIVE_DIR

from imp_common import OUT_DIR, SEED, feature_columns, read_split, read_split_meta
from impR_relaxed import (BYTE_TOTALS, WINDOWS, FROZEN_FUNCTIONAL, Builder, Detectors,
                          boot_ci, build_idx, build_sample, eval_all, fit_fusion_b,
                          make_builder, repair_np, search, validity_report)

warnings.filterwarnings("ignore")

# Stage B / Step 7 reproduction targets (modifiable-only attacker)
S1_TARGETS = {"kitnet_alone": 0.0002, "original_fmax": 0.04, "S3b_alone": 0.977, "improved_b": None}


# -------------------------------------------------- builders that pin feature groups
class FrozenBuilder(Builder):
    """Stage B attacker: byte totals (pad=0) AND windows pinned to their original values."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._win_pin = self.init_D()[:, 24:26].copy()

    def clamp(self, D, budget):
        D = super().clamp(D, budget)
        D[:, 22:24] = 0.0
        D[:, 24:26] = self._win_pin
        return D

    def build(self, D, budget):
        D = D.copy(); D[:, 22:24] = 0.0; D[:, 24:26] = self._win_pin
        return super().build(D, budget)


class WindowFrozenBuilder(Builder):
    """Bytes movable (padding), windows pinned to original (S2 config b)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._win_pin = self.init_D()[:, 24:26].copy()

    def clamp(self, D, budget):
        D = super().clamp(D, budget)
        D[:, 24:26] = self._win_pin
        return D

    def build(self, D, budget):
        D = D.copy(); D[:, 24:26] = self._win_pin
        return super().build(D, budget)


class FullRelaxedBuilder:
    """Strict superset of the Stage B attacker: search ALL 43 modifiable features
    (normalized, Level-1-seeded as in Step 7) PLUS pad byte totals and move windows.
    State D = [43 modifiable norm | 2 byte-pad fraction | 2 window fraction]."""

    def __init__(self, base_raw, columns, I, full_lo_mod, full_span_mod, mod_cols,
                 mod_lo_n, mod_hi_n, wlo, whi, seed_mod_n):
        self.base = base_raw; self.columns = columns; self.I = I
        self.mod_j = np.array([I[c] for c in mod_cols])          # dest indices in my column order
        self.lo_m, self.span_m = full_lo_mod, full_span_mod      # per-mod denorm (generator order)
        self.mod_lo_n, self.mod_hi_n = mod_lo_n, mod_hi_n        # benign bounds (normalized)
        self.wlo, self.whi = wlo, whi
        self.seed_mod_n = seed_mod_n
        self.o_fwd_b = base_raw[:, I["Total Length of Fwd Packets"]].copy()
        self.o_bwd_b = base_raw[:, I["Total Length of Bwd Packets"]].copy()
        self._win_init = np.column_stack([
            np.clip((base_raw[:, I[w]] - wlo[k]) / (whi[k] - wlo[k] if whi[k] > wlo[k] else 1.0), 0, 1)
            for k, w in enumerate(WINDOWS)])
        self.n = len(base_raw)

    def init_D(self):
        D = np.zeros((self.n, 47))
        D[:, :43] = self.seed_mod_n
        D[:, 43:45] = 0.0
        D[:, 45:47] = self._win_init
        return D

    def clamp(self, D, budget):
        D[:, :43] = np.clip(D[:, :43], self.mod_lo_n, self.mod_hi_n)
        D[:, 43:47] = np.clip(D[:, 43:47], 0, 1)
        return D

    def build(self, D, budget):
        I = self.I
        r = self.base.copy()
        r[:, self.mod_j] = D[:, :43] * self.span_m + self.lo_m
        new_fwd = self.o_fwd_b * (1 + D[:, 43] * budget)
        new_bwd = self.o_bwd_b * (1 + D[:, 44] * budget)
        r[:, I["Total Length of Fwd Packets"]] = new_fwd; r[:, I["Subflow Fwd Bytes"]] = new_fwd
        r[:, I["Total Length of Bwd Packets"]] = new_bwd; r[:, I["Subflow Bwd Bytes"]] = new_bwd
        for k, w in enumerate(WINDOWS):
            r[:, I[w]] = self.wlo[k] + D[:, 45 + k] * (self.whi[k] - self.wlo[k])
        return repair_np(r, I)

    def extra_bytes(self, D, budget):
        return self.o_fwd_b * D[:, 43] * budget + self.o_bwd_b * D[:, 44] * budget


def level1_seed(raw_feats, columns, I):
    """Return (mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed_mod_n) for the Level-1 start."""
    m = joblib.load(ADAPTIVE_DIR / "level1_meta.joblib")
    cols_l1 = m["columns"]; mod_idx = m["mod_idx"]
    mod_cols = [cols_l1[i] for i in mod_idx]
    lo_m = m["full_lo"][mod_idx].astype("float64")
    span_m = m["full_span"][mod_idx].astype("float64"); span_m[span_m == 0] = 1.0
    mod_lo_n = m["benign_mod_lo"].astype("float64"); mod_hi_n = m["benign_mod_hi"].astype("float64")
    base_mod = raw_feats[:, [I[c] for c in mod_cols]]
    base_norm = (base_mod - lo_m) / span_m
    torch.manual_seed(SEED)
    gen = Generator(len(mod_idx)); gen.load_state_dict(torch.load(ADAPTIVE_DIR / "level1_generator.pt")); gen.eval()
    with torch.no_grad():
        noise = torch.rand(len(raw_feats), m["noise_dim"])
        seed = torch.clamp(gen(torch.tensor(base_norm, dtype=torch.float32), noise),
                           torch.tensor(mod_lo_n.astype("float32")),
                           torch.tensor(mod_hi_n.astype("float32"))).numpy().astype("float64")
    return mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed


def run_full_relaxed():
    """Full relaxed attacker (43 modifiable + bytes + windows, Level-1 seeded), dedicated
    target per detector at +0% and +300%. Strict superset of the Stage B attacker."""
    s = setup(); det = s["det"]; cols = s["columns"]; I = s["I"]; base = s["raw_feats"]
    mod_cols, lo_m, span_m, mod_lo_n, mod_hi_n, seed = level1_seed(base, cols, I)
    fb = FullRelaxedBuilder(base, cols, I, lo_m, span_m, mod_cols, mod_lo_n, mod_hi_n,
                            s["wlo"], s["whi"], seed)
    scorers = {"improved_b": lambda r: det.improved_b(r),
               "kitnet_alone": lambda r: det.kitnet_alone(r),
               "original_fmax": lambda r: det.original_fmax(r),
               "S3b_alone": lambda r: det.s3b_score(r)}
    rows, valid = [], []
    for budget in (0.0, 3.0):
        for name, sc in scorers.items():
            print(f"=== FULL-RELAXED vs {name}, budget +{int(budget*100)}% (43 mod + bytes + windows, L1 seed) ===", flush=True)
            _, final = search(det, sc, fb, budget, True, f"full_{name}")
            ev = eval_all(det, final, s["s3b_thr"])
            d = ev[name]
            rows.append({"attacker": "full_relaxed_43+bytes+windows", "budget_pct": int(budget * 100),
                         "target_detector": name, "detection": round(d["detection"], 4),
                         "ci_low": round(d["ci_low"], 4), "ci_high": round(d["ci_high"], 4)})
            vr = validity_report(cols, I, final, base, f"full_{name}+{int(budget*100)}%")
            valid.append(vr)
    df = pd.DataFrame(rows); df.to_csv(OUT_DIR / "impS_full_relaxed.csv", index=False)
    vdf = pd.DataFrame(valid); vdf.to_csv(OUT_DIR / "impS_full_relaxed_validity.csv", index=False)
    print("\n=== FULL RELAXED attacker (strict superset; Level-1 seeded, 43 modifiable + bytes + windows) ===")
    print(df.to_string(index=False))
    print("\n=== full-relaxed validity (28 frozen-functional must stay identical) ===")
    print(vdf.to_string(index=False))


# -------------------------------------------------- shared setup
def setup():
    columns = feature_columns(); I = build_idx(columns)
    benign = read_split("benign_train", columns).to_numpy("float64")
    full_lo = benign.min(0); full_span = benign.max(0) - benign.min(0); full_span[full_span == 0] = 1.0
    wlo = benign[:, [I[c] for c in WINDOWS]].min(0); whi = benign[:, [I[c] for c in WINDOWS]].max(0)
    det = Detectors(columns, I)
    det.fusion_b = fit_fusion_b(det, det.s3b)
    bval = read_split("benign_val", columns)
    s3b_thr = float(np.quantile(det.s3b.predict_proba(bval[list(det.s3b.feature_names_in_)])[:, 1],
                                0.99, method="higher"))
    raw_feats, meta = build_sample(columns)
    return dict(columns=columns, I=I, full_lo=full_lo, full_span=full_span, wlo=wlo, whi=whi,
                det=det, bval=bval, s3b_thr=s3b_thr, raw_feats=raw_feats, meta=meta)


def diagonal(det, scorer_name, scorer, builder, budget, s3b_thr):
    """Dedicated search against one detector; return that detector's own detection + full eval."""
    _, final = search(det, scorer, builder, budget, True, scorer_name)
    ev = eval_all(det, final, s3b_thr)
    return final, ev


# -------------------------------------------------- S1
def run_s1():
    s = setup(); det = s["det"]
    print(f"improved_b fusion: coef {np.round(det.fusion_b['coef'],3)} "
          f"intercept {det.fusion_b['intercept']:.3f} thr {det.fusion_b['threshold']:.4f}", flush=True)
    print(f"Sample: {len(s['raw_feats']):,} rows; S1 = Stage B attacker (byte totals + windows frozen)\n", flush=True)
    fb = FrozenBuilder(s["raw_feats"], s["columns"], s["I"], s["full_lo"], s["full_span"],
                       np.zeros(22), np.ones(22), s["wlo"], s["whi"])

    scorers = {"improved_b": lambda r: det.improved_b(r),
               "kitnet_alone": lambda r: det.kitnet_alone(r),
               "original_fmax": lambda r: det.original_fmax(r),
               "S3b_alone": lambda r: det.s3b_score(r)}
    rows = []
    last_final = None
    for name, sc in scorers.items():
        print(f"=== S1 dedicated search vs {name} (budget 0, bytes+windows frozen) ===", flush=True)
        final, ev = diagonal(det, name, sc, fb, 0.0, s["s3b_thr"])
        last_final = final
        d = ev[name]
        tgt = S1_TARGETS[name]
        rows.append({"detector": name, "detection": round(d["detection"], 4),
                     "ci_low": round(d["ci_low"], 4), "ci_high": round(d["ci_high"], 4),
                     "stage_b_target": tgt,
                     "gap": None if tgt is None else round(d["detection"] - tgt, 4)})
    # validity of the frozen-mode set (functional must be fully bit-identical here)
    frozen_all = [c for c in FUNCTIONAL_FEATURES]
    vr = validity_report(s["columns"], s["I"], last_final, s["raw_feats"], "s1_frozen_mode")
    func_identical = bool(np.array_equal(
        last_final[:, [s["I"][c] for c in frozen_all]],
        s["raw_feats"][:, [s["I"][c] for c in frozen_all]]))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "impS_s1_regression.csv", index=False)
    print("\n=== S1 regression vs Stage B targets ===")
    print(df.to_string(index=False))
    print(f"\nvalidity: checker_pass={vr['checker_pass']}  "
          f"all-34-functional bit-identical={func_identical}")
    print(f"Saved impS_s1_regression.csv")


# -------------------------------------------------- S2
def run_s2():
    s = setup(); det = s["det"]; cols = s["columns"]; I = s["I"]
    ids = s["meta"]["row_id"].to_numpy()
    base = s["raw_feats"]

    def detect_all(raw):
        ev = eval_all(det, raw, s["s3b_thr"])
        return {k: ev[k]["detection"] for k in ["improved_b", "S3b_alone", "original_fmax", "kitnet_alone"]}

    def load_adv(path):
        df = pd.read_parquet(OUT_DIR / path)
        df = df.set_index("row_id").loc[ids].reset_index()
        return df[cols].to_numpy("float64")

    rows = []
    # (a) windows movable only, bytes frozen  == B5 improved-target set at budget 0
    a = load_adv("impR_adv_improved_b0.parquet")
    rows.append({"config": "a_windows_only(+0% bytes)", **detect_all(a)})
    # (b) byte totals only (+300%), windows frozen  -> new search vs improved fusion
    wfb = WindowFrozenBuilder(base, cols, I, s["full_lo"], s["full_span"],
                              np.zeros(22), np.ones(22), s["wlo"], s["whi"])
    print("=== S2(b): bytes-only +300% (windows frozen), target improved fusion ===", flush=True)
    _, set_b = search(det, lambda r: det.improved_b(r), wfb, 3.0, True, "s2b_bytes_only")
    rows.append({"config": "b_bytes_only(+300%)", **detect_all(set_b)})
    # (c) both (+300%)  == B5 improved-target set at budget 300
    c = load_adv("impR_adv_improved_b300.parquet")
    rows.append({"config": "c_both(+300%)", **detect_all(c)})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "impS_s2_attribution.csv", index=False)
    print("\n=== S2 attribution: detection of all four detectors ===")
    print(df.round(4).to_string(index=False))
    return set_b  # for S3 if needed


# -------------------------------------------------- S3
def run_s3():
    s = setup(); cols = s["columns"]; I = s["I"]
    ids = s["meta"]["row_id"].to_numpy()
    base = s["raw_feats"]
    adv = pd.read_parquet(OUT_DIR / "impR_adv_improved_b300.parquet").set_index("row_id").loc[ids].reset_index()
    adv_raw = adv[cols].to_numpy("float64")

    rows = []
    for c in cols:
        j = I[c]
        o = base[:, j]; n = adv_raw[:, j]
        denom = np.where(np.abs(o) > 1e-9, np.abs(o), np.nan)
        rel = np.abs(n - o) / denom
        changed = np.abs(n - o) > 1e-6
        rows.append({"feature": c, "share_changed": round(float(changed.mean()), 4),
                     "median_rel_change": round(float(np.nanmedian(np.where(changed, rel, np.nan))) if changed.any() else 0.0, 4)})
    df = pd.DataFrame(rows).sort_values("share_changed", ascending=False)
    df.to_csv(OUT_DIR / "impS_s3_feature_changes.csv", index=False)

    # Init_Win_bytes change share + benign-range check
    win_rows = []
    for k, w in enumerate(WINDOWS):
        j = I[w]
        changed = np.abs(adv_raw[:, j] - base[:, j]) > 1e-6
        in_range = (adv_raw[:, j] >= s["wlo"][k] - 1e-6) & (adv_raw[:, j] <= s["whi"][k] + 1e-6)
        win_rows.append({"window": w, "share_rows_changed": round(float(changed.mean()), 4),
                         "share_in_benign_range": round(float(in_range.mean()), 4),
                         "benign_lo": float(s["wlo"][k]), "benign_hi": float(s["whi"][k])})
    wdf = pd.DataFrame(win_rows)
    wdf.to_csv(OUT_DIR / "impS_s3_windows.csv", index=False)
    print("\n=== S3: top-15 features changed in evading rows (improved-target, +300%) ===")
    print(df.head(15).to_string(index=False))
    print("\n=== S3: Init_Win_bytes change + benign-range membership ===")
    print(wdf.to_string(index=False))


# -------------------------------------------------- S4
def run_s4():
    s = setup(); det = s["det"]; cols = s["columns"]
    base = s["raw_feats"]
    ev = eval_all(det, base, s["s3b_thr"])
    rows = [{"detector": k, "unattacked_detection": round(ev[k]["detection"], 4),
             "ci_low": round(ev[k]["ci_low"], 4), "ci_high": round(ev[k]["ci_high"], 4)}
            for k in ["improved_b", "S3b_alone", "original_fmax", "kitnet_alone"]]

    # augmented fusion clean detection + FPR
    s3b_aug = joblib.load(OUT_DIR / "impR_s3b_aug.joblib")
    det.s3b = s3b_aug; det.s3bi = [s["I"][c] for c in s3b_aug.feature_names_in_]
    det.fusion_b = fit_fusion_b(det, s3b_aug)
    clean = float((det.improved_b(base) > det.fusion_b["threshold"]).mean())
    bl = s["bval"].to_numpy("float64")
    fpr = float((det.improved_b(bl) > det.fusion_b["threshold"]).mean())
    rows.append({"detector": "improved_b_AUGMENTED(clean)", "unattacked_detection": round(clean, 4),
                 "ci_low": None, "ci_high": None})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "impS_s4_baselines.csv", index=False)
    print("\n=== S4: unattacked baselines on this exact sample ===")
    print(df.to_string(index=False))
    print(f"augmented improved fusion: clean detection {clean:.4f}, benign_val FPR {fpr:.4f}")


# -------------------------------------------------- S5
def run_s5():
    s = setup(); det = s["det"]; cols = s["columns"]; I = s["I"]
    base = s["raw_feats"]
    s3b_aug = joblib.load(OUT_DIR / "impR_s3b_aug.joblib")
    det.s3b = s3b_aug; det.s3bi = [I[c] for c in s3b_aug.feature_names_in_]
    det.fusion_b = fit_fusion_b(det, s3b_aug)
    s3b_thr_aug = float(np.quantile(
        s3b_aug.predict_proba(s["bval"][list(s3b_aug.feature_names_in_)])[:, 1], 0.99, method="higher"))
    builder = make_builder(base, cols, I, s["full_lo"], s["full_span"], s["wlo"], s["whi"])

    rows = []
    for budget in (0.0, 1.0, 3.0):
        print(f"=== S5 ADAPTIVE vs AUGMENTED improved fusion, budget +{int(budget*100)}% ===", flush=True)
        _, final = search(det, lambda r: det.improved_b(r), builder, budget, True, "s5_adaptive_aug")
        ev = eval_all(det, final, s3b_thr_aug)
        d = ev["improved_b"]
        rows.append({"budget_pct": int(budget * 100), "detector": "improved_b_aug_ADAPTIVE",
                     "detection": round(d["detection"], 4), "ci_low": round(d["ci_low"], 4),
                     "ci_high": round(d["ci_high"], 4)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "impS_s5_adaptive.csv", index=False)
    print("\n=== S5: augmented improved fusion under an ADAPTIVE relaxed attacker ===")
    print(df.to_string(index=False))
    print("(compare with the ~0.88 transfer figure from B5 R4, where the attacker targeted the UN-augmented fusion)")


# -------------------------------------------------- S6
def run_s6():
    s = setup(); det = s["det"]; cols = s["columns"]; I = s["I"]
    base = s["raw_feats"]
    s3b_cols = list(det.s3b.feature_names_in_)                 # S3(b): no port
    s3d_cols = [c for c in s3b_cols if c not in WINDOWS]       # S3(d): no port, no windows
    ben = read_split("benign_train", s3d_cols).sample(n=N_BENIGN_TRAIN, random_state=RANDOM_STATE)
    att = read_split("timing_train_attack", s3d_cols)
    X = pd.concat([ben, att], ignore_index=True)
    y = np.r_[np.zeros(len(ben), int), np.ones(len(att), int)]
    s3d = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced",
                                 random_state=RANDOM_STATE).fit(X, y)
    joblib.dump(s3d, OUT_DIR / "impS_s3_d.joblib")

    det.s3b = s3d; det.s3bi = [I[c] for c in s3d.feature_names_in_]
    det.fusion_b = fit_fusion_b(det, s3d)
    s3d_thr = float(np.quantile(
        s3d.predict_proba(s["bval"][s3d_cols])[:, 1], 0.99, method="higher"))

    clean = float((det.improved_b(base) > det.fusion_b["threshold"]).mean())
    fpr = float((det.improved_b(s["bval"].to_numpy("float64")) > det.fusion_b["threshold"]).mean())
    s3d_clean = float((s3d.predict_proba(base[:, det.s3bi])[:, 1] > s3d_thr).mean())

    builder = make_builder(base, cols, I, s["full_lo"], s["full_span"], s["wlo"], s["whi"])
    rows = [{"metric": "S3(d)_alone_clean", "value": round(s3d_clean, 4)},
            {"metric": "improved_d_fusion_clean", "value": round(clean, 4)},
            {"metric": "improved_d_fusion_FPR", "value": round(fpr, 4)}]
    for budget in (0.0, 3.0):
        print(f"=== S6 relaxed attacker vs improved fusion with S3(d), budget +{int(budget*100)}% ===", flush=True)
        _, final = search(det, lambda r: det.improved_b(r), builder, budget, True, "s6_s3d")
        ev = eval_all(det, final, s3d_thr)
        d = ev["improved_b"]
        rows.append({"metric": f"improved_d_detection_+{int(budget*100)}%",
                     "value": round(d["detection"], 4),
                     "ci": f"[{d['ci_low']:.4f}, {d['ci_high']:.4f}]"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "impS_s6_s3d.csv", index=False)
    print("\n=== S6: S3(d) = S3(b) without Init_Win_bytes ===")
    print(df.to_string(index=False))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "s1"
    if mode == "s1":
        run_s1()
    elif mode == "rest":
        run_s4()   # fast baselines first
        run_s2()
        run_s3()
        run_full_relaxed()   # strict-superset attacker (gated on S1 passing S3(b)+improved)
        run_s5()
        run_s6()
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
