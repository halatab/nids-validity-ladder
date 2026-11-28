"""Stage A shared helpers: improved fusion on CICIDS2017, VALIDATION DATA ONLY.

Everything new is written under results_improved/ with the prefix "imp_". No file in
results/ or splits/ is modified. A hard guard (`read_split`) refuses to read any test
split, so no Stage A script can touch benign_test or attack_test even by mistake.

The generators, the repair recipe and the plausibility checker are imported from the
existing (frozen) Step 6 / Step 7 code and used inference-only.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from step5a_fusion_tune import benign_percentile          # exact normalisation reused
from step6_config import validate_feature_lists
from step6b_train_gan import Generator                      # generator architecture
from step6_checks import any_violation, report              # calibrated checker
from step6e_repair import repair                            # approved repair recipe

SEED = 42
SPLIT_DIR = Path("splits")
RESULTS_DIR = Path("results")
OUT_DIR = Path("results_improved")

KITNET_MODEL = RESULTS_DIR / "kitnet_model.joblib"
FROZEN_2017 = RESULTS_DIR / "fusion_frozen.joblib"
MERGED_SCORES = RESULTS_DIR / "merged_scores.parquet"
STEP6_META = RESULTS_DIR / "evasion" / "generator_meta.joblib"
STEP6_GEN = RESULTS_DIR / "evasion" / "generator.pt"
LEVEL1_META = RESULTS_DIR / "evasion_adaptive" / "level1_meta.joblib"
LEVEL1_GEN = RESULTS_DIR / "evasion_adaptive" / "level1_generator.pt"

# --- The guard -----------------------------------------------------------------
TEST_TOKENS = ("benign_test", "attack_test", "_test")


def _assert_not_test(name: str) -> None:
    low = str(name).lower()
    if any(tok in low for tok in TEST_TOKENS):
        raise RuntimeError(
            f"Stage A is validation-only: refusing to read a test split ({name!r}). "
            "No Stage A script may load benign_test or attack_test."
        )


def read_split(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read splits/<name>.parquet, but raise if <name> names a test split."""
    _assert_not_test(name)
    return pd.read_parquet(SPLIT_DIR / f"{name}.parquet", columns=columns)


def read_split_meta(name: str) -> pd.DataFrame:
    _assert_not_test(name)
    return pd.read_parquet(SPLIT_DIR / f"{name}_meta.parquet")


def read_merged_validation() -> pd.DataFrame:
    """benign_val + fusion_val_attack rows of the frozen merged score table.

    The merged table also contains test rows; they are filtered out here and the
    guard confirms only validation splits remain.
    """
    df = pd.read_parquet(MERGED_SCORES, filters=[("split", "in", ["benign_val", "fusion_val_attack"])])
    if set(df["split"]) - {"benign_val", "fusion_val_attack"}:
        raise RuntimeError("merged table returned a non-validation split")
    return df


def feature_columns() -> list[str]:
    return validate_feature_lists()


# --- Generator inference (functional features kept bit-identical) --------------
def apply_generator(meta_blob: dict, state_path: Path, raw: np.ndarray, seed: int) -> np.ndarray:
    """Perturb only the modifiable columns of `raw` (float32, in `columns` order).

    Mirrors step6c_generate exactly: normalise, run G on the modifiable block plus
    noise, clamp to the benign modifiable range, denormalise, and overwrite only the
    modifiable columns so every functional feature stays bit-identical to the input.
    """
    mod_idx = meta_blob["mod_idx"]
    full_lo, full_span = meta_blob["full_lo"], meta_blob["full_span"]
    clip_lo = torch.tensor(meta_blob["benign_mod_lo"], dtype=torch.float32)
    clip_hi = torch.tensor(meta_blob["benign_mod_hi"], dtype=torch.float32)

    torch.manual_seed(seed)
    generator = Generator(len(mod_idx))
    generator.load_state_dict(torch.load(state_path))
    generator.eval()

    norm = torch.tensor(((raw - full_lo) / full_span).astype("float32"))
    adv = raw.copy()
    with torch.no_grad():
        for start in range(0, len(norm), 8192):
            block = norm[start:start + 8192]
            noise = torch.rand(len(block), meta_blob["noise_dim"])
            gen = torch.clamp(generator(block[:, mod_idx], noise), clip_lo, clip_hi).numpy()
            adv[start:start + 8192, mod_idx] = gen * full_span[mod_idx] + full_lo[mod_idx]
    return adv


def generate_repaired(split: str, generator: str, columns: list[str], seed: int) -> tuple[pd.DataFrame, dict]:
    """Attack rows of `split`, perturbed by `generator` ('unaware'|'level1'), then
    repaired. Returns a 77-column frame plus a pass-rate stats dict.
    """
    meta_blob = joblib.load(STEP6_META if generator == "unaware" else LEVEL1_META)
    state = STEP6_GEN if generator == "unaware" else LEVEL1_GEN
    raw = read_split(split, columns).to_numpy("float32")
    adv_raw = apply_generator(meta_blob, state, raw, seed)

    adv = pd.DataFrame(adv_raw, columns=columns)
    orig = pd.DataFrame(raw, columns=columns)
    fun_cols = [columns[i] for i in meta_blob["fun_idx"]]

    repaired = repair(adv)
    # Functional features must be bit-identical to the originals after repair too.
    functional_identical = bool(np.array_equal(repaired[fun_cols].to_numpy(), orig[fun_cols].to_numpy()))
    pass_before = float((~any_violation(adv)).mean())
    pass_after = float((~any_violation(repaired)).mean())
    stats = {
        "split": split, "generator": generator, "rows": len(repaired),
        "pass_rate_before_repair": round(pass_before, 6),
        "pass_rate_after_repair": round(pass_after, 6),
        "functional_identical": functional_identical,
    }
    return repaired[columns], stats


# --- KitNET scoring (inference only; the saved model is never retrained) --------
def kitnet_raw_scores(feat: pd.DataFrame, columns: list[str], progress: int = 50_000) -> np.ndarray:
    import time
    net = joblib.load(KITNET_MODEL)
    arr = feat[columns].to_numpy("float64")
    out = np.empty(len(arr))
    t0 = time.perf_counter()
    for i, row in enumerate(arr):
        out[i] = net.execute(row)
        if (i + 1) % progress == 0:
            print(f"    KitNET scored {i + 1:,}/{len(arr):,} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return out


def kitnet_reference() -> np.ndarray:
    """The frozen benign_val KitNET reference used to percentile-normalise S1."""
    return joblib.load(FROZEN_2017)["kitnet_reference"]
