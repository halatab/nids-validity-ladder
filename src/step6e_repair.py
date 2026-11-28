"""Step 5 item 3: PROTOTYPE repair of the idealized adversarial rows.

Run from the project folder, after step6c_generate.py.

This is a PROPOSAL prototype, not the final Step 6 pipeline. It shows what a
"recompute derived features from core ones" repair would do: how many rows become
physically plausible, and whether making the attack realistic costs it evasion.
Nothing here is fed to the real detectors yet.

It also saves the three attack-set versions, each with row IDs, so none is lost:
  (a) adversarial_idealized.parquet   raw generator output            (from step6c)
  (b) adversarial_filtered.parquet    rejection only: rows of (a) that already pass
  (c) adversarial_repaired.parquet    repaired, then re-checked

Which features are DERIVED (recomputed) vs CORE (left as generated):

  CORE  (the attacker's chosen "shape"): Flow Duration; the per-direction IAT
        totals/means/stds; the fwd/bwd packet-length mean/std; active/idle means/stds.
  DERIVED (recomputed so the row is self-consistent):
    * Rates            Flow/Fwd/Bwd Bytes-or-Packets per second = fixed counts and
                       byte totals (functional) divided by Flow Duration.
    * Variance         Packet Length Variance = Packet Length Std**2.
    * Aggregate sizes  Max/Min Packet Length = max/min of the fwd and bwd extremes;
                       Average Packet Size = total bytes / total packets (functional);
                       Avg Fwd/Bwd Segment Size = fwd/bwd packet-length mean.
    * Ordering         IAT totals/maxima are capped at Flow Duration (a flow cannot
                       contain a gap longer than itself); per-direction min<=max;
                       active/idle min<=max and idle<=duration.
    * Non-negativity   features that cannot be negative are clipped at 0.
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from step6_checks import NON_NEGATIVE, any_violation, report
from step6_config import EVASION_DIR

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ADVERSARIAL_PATH = EVASION_DIR / "adversarial_idealized.parquet"
FILTERED_PATH = EVASION_DIR / "adversarial_filtered.parquet"
REPAIRED_PATH = EVASION_DIR / "adversarial_repaired.parquet"
SUMMARY_PATH = EVASION_DIR / "repair_prototype_summary.csv"

ID_COLUMNS = ["row_id", "Label", "split"]


def repair(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute derived features so a row obeys the physical checks. Core stays."""
    r = df.copy()
    dur_us = r["Flow Duration"].to_numpy()
    dur_s = np.where(dur_us > 0, dur_us / 1e6, np.nan)
    total_bytes = (r["Total Length of Fwd Packets"] + r["Total Length of Bwd Packets"]).to_numpy()
    total_pkts = (r["Total Fwd Packets"] + r["Total Backward Packets"]).to_numpy()

    # Rates from fixed counts/bytes and the (modifiable) duration.
    with np.errstate(divide="ignore", invalid="ignore"):
        r["Flow Bytes/s"] = np.where(dur_us > 0, total_bytes / dur_s, 0.0)
        r["Flow Packets/s"] = np.where(dur_us > 0, total_pkts / dur_s, 0.0)
        r["Fwd Packets/s"] = np.where(dur_us > 0, r["Total Fwd Packets"].to_numpy() / dur_s, 0.0)
        r["Bwd Packets/s"] = np.where(dur_us > 0, r["Total Backward Packets"].to_numpy() / dur_s, 0.0)

    # Per-direction packet-length min<=max, then aggregate size features.
    for side in ("Fwd", "Bwd"):
        hi = np.maximum(r[f"{side} Packet Length Max"], r[f"{side} Packet Length Min"])
        lo = np.minimum(r[f"{side} Packet Length Max"], r[f"{side} Packet Length Min"])
        r[f"{side} Packet Length Max"], r[f"{side} Packet Length Min"] = hi, lo
    r["Max Packet Length"] = np.maximum(r["Fwd Packet Length Max"], r["Bwd Packet Length Max"])
    r["Min Packet Length"] = np.minimum(r["Fwd Packet Length Min"], r["Bwd Packet Length Min"])
    r["Avg Fwd Segment Size"] = r["Fwd Packet Length Mean"]
    r["Avg Bwd Segment Size"] = r["Bwd Packet Length Mean"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r["Average Packet Size"] = np.where(total_pkts > 0, total_bytes / total_pkts, 0.0)
    r["Packet Length Variance"] = r["Packet Length Std"].to_numpy() ** 2

    # Timing ordering: a flow cannot hold a gap longer than its own duration.
    r["Flow IAT Max"] = np.minimum(r["Flow IAT Max"], dur_us)
    r["Fwd IAT Total"] = np.minimum(r["Fwd IAT Total"], dur_us)
    r["Bwd IAT Total"] = np.minimum(r["Bwd IAT Total"], dur_us)
    r["Fwd IAT Max"] = np.minimum(r["Fwd IAT Max"], r["Fwd IAT Total"])
    r["Bwd IAT Max"] = np.minimum(r["Bwd IAT Max"], r["Bwd IAT Total"])
    for prefix, cap in (("Flow IAT", "Flow IAT Max"), ("Fwd IAT", "Fwd IAT Max"), ("Bwd IAT", "Bwd IAT Max")):
        r[f"{prefix} Min"] = np.minimum(r[f"{prefix} Min"], r[cap])

    # Active / idle ordering, idle cannot exceed the flow duration.
    for kind in ("Active", "Idle"):
        hi = np.maximum(r[f"{kind} Max"], r[f"{kind} Min"])
        lo = np.minimum(r[f"{kind} Max"], r[f"{kind} Min"])
        r[f"{kind} Max"], r[f"{kind} Min"] = hi, lo
    r["Idle Max"] = np.minimum(r["Idle Max"], dur_us)
    r["Idle Min"] = np.minimum(r["Idle Min"], r["Idle Max"])

    # Non-negativity.
    for col in NON_NEGATIVE:
        r[col] = np.maximum(r[col].to_numpy(), 0.0)
    return r


def evasion_rate(surrogate, df: pd.DataFrame, columns: list[str]) -> float:
    """Fraction of rows the surrogate calls normal (i.e. the attack evaded it)."""
    if len(df) == 0:
        return float("nan")
    proba = surrogate.predict_proba(df[columns])[:, 1]
    return float((proba < 0.5).mean())


def main() -> None:
    meta = joblib.load(EVASION_DIR / "generator_meta.joblib")
    columns = meta["columns"]
    surrogate = joblib.load(EVASION_DIR / "surrogate_rf.joblib")
    surrogate.n_jobs = 1

    idealized = pd.read_parquet(ADVERSARIAL_PATH)
    feat = idealized[columns]
    print(f"Loaded idealized (version a): {len(idealized):,} rows")

    # (b) rejection only.
    passes_a = ~any_violation(feat)
    filtered = idealized[passes_a].reset_index(drop=True)
    filtered.to_parquet(FILTERED_PATH, index=False)

    # (c) repair, then re-check.
    repaired_feat = repair(feat)
    passes_c = ~any_violation(repaired_feat)
    repaired = idealized[ID_COLUMNS].copy()
    repaired[columns] = repaired_feat[columns].to_numpy()
    repaired["passes_checks"] = passes_c
    repaired.to_parquet(REPAIRED_PATH, index=False)

    print("\n=== Pass rate under the calibrated checker ===")
    print(f"(a) idealized, before repair : {passes_a.mean() * 100:.2f}% pass ({passes_a.sum():,} rows)")
    print(f"(c) after repair             : {passes_c.mean() * 100:.2f}% pass ({passes_c.sum():,} rows)")
    print("\nRemaining failures after repair:")
    print(report(repaired_feat).to_string())

    print("\n=== Surrogate evasion rate (fraction the surrogate calls normal) ===")
    rows = [
        ("a) idealized, all", evasion_rate(surrogate, feat, columns), len(feat)),
        ("b) idealized, passing only", evasion_rate(surrogate, feat[passes_a], columns), int(passes_a.sum())),
        ("c) repaired, all", evasion_rate(surrogate, repaired_feat, columns), len(repaired_feat)),
        ("c) repaired, passing only", evasion_rate(surrogate, repaired_feat[passes_c], columns), int(passes_c.sum())),
    ]
    summary = pd.DataFrame(rows, columns=["set", "evasion_rate", "n_rows"])
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.round(4).to_string(index=False))

    print(f"\nSaved (b) {FILTERED_PATH}\n      (c) {REPAIRED_PATH}\n      {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
