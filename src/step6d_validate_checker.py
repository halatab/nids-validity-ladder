"""Step 5 item 2: validate the plausibility checker on REAL CICIDS data.

Run from the project folder. The checker is meant to catch rows that are LESS
plausible than real CICFlowMeter output, so real rows should almost all pass. This
measures the strict pass rate on real benign and real attack rows, then shows why
the few real failures happen, so tolerances can be set from real data alone.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from step6_checks import DEFAULT_TOL, NON_NEGATIVE, ORDERING_RULES, any_violation, report

CLEAN_PATH = Path("cicids2017_clean.parquet")
SEED = 42
N_SAMPLE = 100_000


def sample_real(df: pd.DataFrame, is_attack: int) -> pd.DataFrame:
    subset = df[df["is_attack"] == is_attack]
    return subset.sample(n=min(N_SAMPLE, len(subset)), random_state=SEED)


def negative_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NON_NEGATIVE:
        values = df[col].to_numpy()
        neg = values < 0
        if neg.any():
            rows.append({"feature": col, "n_negative": int(neg.sum()),
                         "pct": round(neg.mean() * 100, 3), "min_value": float(values.min())})
    return pd.DataFrame(rows).sort_values("n_negative", ascending=False)


def ordering_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (larger, smaller) in ORDERING_RULES.items():
        big = df[larger].to_numpy()
        small = df[smaller].to_numpy()
        excess = small - big  # positive = violation of "big >= small"
        viol = excess > 0
        rel = excess[viol] / (np.abs(big[viol]) + 1.0)
        rows.append({
            "check": name,
            "n_violating": int(viol.sum()),
            "pct": round(viol.mean() * 100, 3),
            "excess_p99": float(np.percentile(excess[viol], 99)) if viol.any() else 0.0,
            "excess_max": float(excess[viol].max()) if viol.any() else 0.0,
            "rel_excess_p99": float(np.percentile(rel, 99)) if viol.any() else 0.0,
            "rel_excess_max": float(rel.max()) if viol.any() else 0.0,
        })
    return pd.DataFrame(rows).sort_values("n_violating", ascending=False)


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH, columns=list(dict.fromkeys(
        NON_NEGATIVE + [c for pair in ORDERING_RULES.values() for c in pair] + ["is_attack"]
    )))
    benign = sample_real(df, 0)
    attack = sample_real(df, 1)
    print(f"Real sample: {len(benign):,} benign, {len(attack):,} attack (seed {SEED})")

    for name, sample in (("REAL BENIGN", benign), ("REAL ATTACK", attack)):
        print(f"\n=== Strict checker (tol=0) on {name} ===")
        print(report(sample).to_string())

    print("\n=== Why real rows fail: negative non-negative features (both samples) ===")
    both = pd.concat([benign, attack], ignore_index=True)
    print(negative_diagnostics(both).to_string(index=False) or "none")

    print("\n=== Why real rows fail: ordering violations and their size (both samples) ===")
    print(ordering_diagnostics(both).to_string(index=False))

    print("\n=== Tolerance sweep for the 3 duration checks: real ANY-fail % ===")
    candidates = [
        {"rel": 0.0, "abs": 0.0}, {"rel": 0.005, "abs": 1000.0},
        {"rel": 0.01, "abs": 1000.0}, {"rel": 0.02, "abs": 1000.0},
        {"rel": 0.05, "abs": 1000.0},
    ]
    sweep = []
    for cand in candidates:
        tol = {"neg_tol": 0.0, **cand}
        sweep.append({
            "rel": cand["rel"], "abs": cand["abs"],
            "benign_fail_pct": round(any_violation(benign, tol).mean() * 100, 3),
            "attack_fail_pct": round(any_violation(attack, tol).mean() * 100, 3),
        })
    print(pd.DataFrame(sweep).to_string(index=False))

    print(f"\n=== Chosen tolerance {DEFAULT_TOL}: final real pass rates ===")
    for name, sample in (("REAL BENIGN", benign), ("REAL ATTACK", attack)):
        fail = any_violation(sample).mean()
        print(f"{name}: pass {100 * (1 - fail):.3f}%  (fail {100 * fail:.3f}%)")


if __name__ == "__main__":
    main()
