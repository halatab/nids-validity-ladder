"""Stage A1: adversarial training/tuning data on the VALIDATION attack halves.

Applies the Step 6 generator ("unaware", surrogate-only) and the Level 1 generator
(KitNET-aware), inference only, to:
  * timing_train_attack  -> rows used to RETRAIN the trees (S2), and
  * fusion_val_attack     -> rows used to TUNE the fusion.
attack_test is never touched (the guard in imp_common forbids it).

Each perturbed set is repaired with the approved recipe and run through the
calibrated checker; pass rates are reported. Sets are saved under results_improved/.
"""

import joblib
import pandas as pd

from imp_common import OUT_DIR, SEED, feature_columns, generate_repaired, read_split_meta

SPLITS = ["timing_train_attack", "fusion_val_attack"]
GENERATORS = ["unaware", "level1"]
# Distinct, fixed seeds per (split, generator) so the noise draw is reproducible.
SEED_OFFSET = {("timing_train_attack", "unaware"): 1, ("timing_train_attack", "level1"): 2,
               ("fusion_val_attack", "unaware"): 3, ("fusion_val_attack", "level1"): 4}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = feature_columns()
    stats_rows = []
    for split in SPLITS:
        meta = read_split_meta(split)
        for gen in GENERATORS:
            seed = SEED + SEED_OFFSET[(split, gen)]
            print(f"\n=== {split} x {gen} (seed {seed}) ===", flush=True)
            repaired, stats = generate_repaired(split, gen, columns, seed)
            out = repaired.copy()
            out.insert(0, "row_id", meta["row_id"].to_numpy())
            out.insert(1, "Label", meta["Label"].to_numpy())
            out.insert(2, "split", split)
            out.insert(3, "generator", gen)
            path = OUT_DIR / f"imp_adv_{split}_{gen}.parquet"
            out.to_parquet(path, index=False)
            stats["path"] = path.name
            stats_rows.append(stats)
            print(f"rows {stats['rows']:,}  pass before repair {stats['pass_rate_before_repair']*100:.2f}%  "
                  f"after {stats['pass_rate_after_repair']*100:.2f}%  functional_identical {stats['functional_identical']}")

    report = pd.DataFrame(stats_rows)
    report.to_csv(OUT_DIR / "imp_a1_passrates.csv", index=False)
    print("\n=== A1 pass-rate report (results_improved/imp_a1_passrates.csv) ===")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
