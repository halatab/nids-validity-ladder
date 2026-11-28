"""Step 5F/G: generate adversarial test-split attacks and measure the perturbation.

Run from the project folder, after step6b_train_gan.py.

Part F applies the trained generator (inference only) to the attack rows of the
fixed evaluation sample, test split only, and saves them with row IDs.
Part G reports how far each feature moved and how many rows became physically
impossible. Impossible rows are NOT repaired: step 6 filters them and the rejection
rate is itself a result.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from step6_config import EVASION_DIR, MODIFIABLE_FEATURES, SPLIT_DIR
from step6_checks import any_violation, report
from step6b_train_gan import Generator

EVAL_SAMPLE_PATH = Path("results/eval_sample_row_ids.parquet")
ADVERSARIAL_PATH = EVASION_DIR / "adversarial_idealized.parquet"
CHANGE_PATH = EVASION_DIR / "feature_mean_abs_change.csv"
IMPOSSIBLE_PATH = EVASION_DIR / "impossibility_report.csv"


def load_test_attack_rows(columns: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Attack rows of the fixed eval sample, test split only, with their metadata."""
    sample = pd.read_parquet(EVAL_SAMPLE_PATH)
    wanted = set(sample.loc[sample["split"] == "attack_test", "row_id"])
    meta = pd.read_parquet(SPLIT_DIR / "attack_test_meta.parquet")
    keep = meta["row_id"].isin(wanted).to_numpy()
    features = pd.read_parquet(SPLIT_DIR / "attack_test.parquet", columns=columns).to_numpy("float32")[keep]
    return features, meta[keep].reset_index(drop=True)


def main() -> None:
    meta_blob = joblib.load(EVASION_DIR / "generator_meta.joblib")
    columns = meta_blob["columns"]
    mod_idx, fun_idx = meta_blob["mod_idx"], meta_blob["fun_idx"]
    full_lo, full_span = meta_blob["full_lo"], meta_blob["full_span"]
    clip_lo = torch.tensor(meta_blob["benign_mod_lo"], dtype=torch.float32)
    clip_hi = torch.tensor(meta_blob["benign_mod_hi"], dtype=torch.float32)

    torch.manual_seed(meta_blob["seed"])
    generator = Generator(len(mod_idx))
    generator.load_state_dict(torch.load(EVASION_DIR / "generator.pt"))
    generator.eval()

    raw, meta = load_test_attack_rows(columns)
    print(f"Test-split attack rows to perturb: {len(raw):,}")

    norm_t = torch.tensor((raw - full_lo) / full_span)
    # Start from the exact original rows; only the modifiable columns are replaced,
    # so functional features stay bit-identical to the originals.
    adv_raw = raw.copy()
    with torch.no_grad():
        for start in range(0, len(norm_t), 8192):
            block = norm_t[start:start + 8192]
            noise = torch.rand(len(block), meta_blob["noise_dim"])
            generated = torch.clamp(generator(block[:, mod_idx], noise), clip_lo, clip_hi).numpy()
            adv_raw[start:start + 8192, mod_idx] = generated * full_span[mod_idx] + full_lo[mod_idx]

    original_df = pd.DataFrame(raw, columns=columns)
    adv_df = pd.DataFrame(adv_raw, columns=columns)

    # --- Part F: save adversarial rows with IDs and the list of changed features ---
    out = adv_df.copy()
    out.insert(0, "row_id", meta["row_id"].to_numpy())
    out.insert(1, "Label", meta["Label"].to_numpy())
    out.insert(2, "split", "attack_test")
    out["changed_features"] = ";".join(MODIFIABLE_FEATURES)
    out.to_parquet(ADVERSARIAL_PATH, index=False)
    print(f"Saved {ADVERSARIAL_PATH}: {out.shape[0]:,} rows x {out.shape[1]} columns")
    print(f"Changed {len(MODIFIABLE_FEATURES)} modifiable features; {len(fun_idx)} functional features untouched")

    # Confirm functional features really did not move.
    functional_unchanged = np.allclose(original_df.iloc[:, fun_idx], adv_df.iloc[:, fun_idx])
    print(f"functional features unchanged: {functional_unchanged}")

    # --- Part G: per-feature mean absolute change (modifiable features, raw units) ---
    change = (adv_df[MODIFIABLE_FEATURES] - original_df[MODIFIABLE_FEATURES]).abs().mean()
    change = change.sort_values(ascending=False)
    change.to_csv(CHANGE_PATH, header=["mean_abs_change"])
    print("\n=== Mean absolute change per modifiable feature (top 15, raw units) ===")
    print(change.head(15).round(3).to_string())

    # --- Part G: physically impossible rows (not repaired), using the real-data-
    #            calibrated checker so counts mean the same as on real traffic ---
    gen_report = report(adv_df)["rows_failing"]
    orig_report = report(original_df)["rows_failing"]
    combined = pd.DataFrame({"generated": gen_report, "original_attacks": orig_report})
    combined["generated_pct"] = (combined["generated"] / len(adv_df) * 100).round(2)
    combined.to_csv(IMPOSSIBLE_PATH)
    print("\n=== Physically impossible rows (counts; a row can fail several checks) ===")
    print(combined.to_string())
    impossible = int(any_violation(adv_df).sum())
    worst = gen_report.drop("ANY_check_failed").idxmax()
    print(f"\nGenerated rows failing at least one check: {impossible:,} of {len(adv_df):,} "
          f"({impossible / len(adv_df) * 100:.2f}%)")
    print(f"Most common failure: {worst} ({gen_report[worst]:,} rows)")
    print("These rows are kept as-is; step 6 will filter them and report the rejection rate.")


if __name__ == "__main__":
    main()
