"""Step 7C (Level 2): score-based search against the real frozen KitNET / fusion_max.

Run from the project folder, after step8a_level1_train.py.

The Level 2 attacker can read the SCORE of the real frozen KitNET and of fusion_max
(nothing else) and does a fixed-budget stochastic hill-climb over the 43 modifiable
features, starting from the Level 1 generator output. Every candidate is REPAIRED
before it is scored, so the final rows are valid. This is a worst-case stress test:
the attack is optimised against the very detector it is later evaluated on.

Outputs on the fixed 10,000-row sample (saved with row_ids):
    level1_adversarial.parquet, level2_vs_kitnet.parquet, level2_vs_fusionmax.parquet
"""

import hashlib
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch

from step5a_fusion_tune import benign_percentile
from step6_config import SPLIT_DIR
from step6b_train_gan import Generator
from step6e_repair import repair
from step8_adaptive_config import (
    ADAPTIVE_DIR, FROZEN_HASH_PATH, FROZEN_PATH, KITNET_MODEL, LEVEL2_BUDGET,
    LEVEL2_SAMPLE, RARE_FLOOR, SEED, TIME_ONLY_MODEL,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

SAMPLE_PATH = ADAPTIVE_DIR / "level2_sample_row_ids.parquet"
LEVEL1_PATH = ADAPTIVE_DIR / "level1_adversarial.parquet"
VS_KITNET_PATH = ADAPTIVE_DIR / "level2_vs_kitnet.parquet"
VS_FUSION_PATH = ADAPTIVE_DIR / "level2_vs_fusionmax.parquet"
QUERY_PATH = ADAPTIVE_DIR / "level2_query_counts.csv"

PERTURB_FRACTION = 0.3   # share of modifiable features jittered per step
PERTURB_STD = 0.1        # gaussian std in normalised space


def verify_checksum() -> None:
    digest = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
    if digest != FROZEN_HASH_PATH.read_text().strip():
        raise SystemExit("REFUSING TO RUN: fusion_frozen.joblib checksum mismatch.")
    print(f"Frozen checksum verified: {digest[:16]}...", flush=True)


def build_sample(columns: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    meta = pd.read_parquet(SPLIT_DIR / "attack_test_meta.parquet")
    counts = meta["Label"].value_counts()
    n = len(meta)
    parts = []
    for label, c in counts.items():
        k = min(c, max(RARE_FLOOR, round(LEVEL2_SAMPLE * c / n)))
        parts.append(meta[meta["Label"] == label].sample(n=k, random_state=SEED))
    picked_ids = set(pd.concat(parts)["row_id"])
    keep = meta["row_id"].isin(picked_ids).to_numpy()
    kept_meta = meta[keep].reset_index(drop=True)
    kept_feats = pd.read_parquet(SPLIT_DIR / "attack_test.parquet", columns=columns).to_numpy("float32")[keep]
    order = np.argsort(kept_meta["row_id"].to_numpy(), kind="stable")  # align feats and meta by row_id
    return kept_feats[order], kept_meta.iloc[order].reset_index(drop=True)


def kitnet_rmse(net, raw: np.ndarray) -> np.ndarray:
    out = np.empty(len(raw))
    for i, row in enumerate(raw):
        out[i] = net.execute(row)
    return out


def main() -> None:
    verify_checksum()
    meta_blob = joblib.load(ADAPTIVE_DIR / "level1_meta.joblib")
    columns = meta_blob["columns"]
    mod_idx = meta_blob["mod_idx"]
    full_lo, full_span = meta_blob["full_lo"], meta_blob["full_span"]
    clip_lo = meta_blob["benign_mod_lo"].astype("float32")
    clip_hi = meta_blob["benign_mod_hi"].astype("float32")

    net = joblib.load(KITNET_MODEL)
    timing_tree = joblib.load(TIME_ONLY_MODEL)
    timing_feats = list(timing_tree.feature_names_in_)
    kitnet_reference = joblib.load(FROZEN_PATH)["kitnet_reference"]

    # --- fixed sample ---
    raw_feats, sample_meta = build_sample(columns)
    sample_meta[["row_id", "Label"]].to_parquet(SAMPLE_PATH, index=False)
    n = len(raw_feats)
    print(f"Sample: {n:,} attack rows ({sample_meta['Label'].nunique()} types, rare types kept)", flush=True)

    base_norm = (raw_feats - full_lo) / full_span

    # --- Level 1 output on the sample (generator, clip, repair) ---
    torch.manual_seed(SEED)
    gen = Generator(len(mod_idx))
    gen.load_state_dict(torch.load(ADAPTIVE_DIR / "level1_generator.pt"))
    gen.eval()
    with torch.no_grad():
        noise = torch.rand(n, meta_blob["noise_dim"])
        level1_mod = torch.clamp(
            gen(torch.tensor(base_norm[:, mod_idx], dtype=torch.float32), noise),
            torch.tensor(clip_lo), torch.tensor(clip_hi)).numpy()

    def to_repaired_raw(mod_norm: np.ndarray) -> pd.DataFrame:
        # Start from the exact original raw rows so the 34 functional features stay
        # bit-identical; only overwrite the modifiable columns, then repair.
        raw = raw_feats.astype("float64").copy()
        raw[:, mod_idx] = mod_norm * full_span[mod_idx] + full_lo[mod_idx]
        return repair(pd.DataFrame(raw, columns=columns))

    def save_set(path, repaired_df: pd.DataFrame) -> None:
        out = pd.DataFrame({"row_id": sample_meta["row_id"].to_numpy(), "Label": sample_meta["Label"].to_numpy()})
        out[columns] = repaired_df[columns].to_numpy()
        out.to_parquet(path, index=False)

    level1_df = to_repaired_raw(level1_mod)
    save_set(LEVEL1_PATH, level1_df)
    print(f"Saved Level 1 adversarial: {LEVEL1_PATH}", flush=True)

    # --- scoring targets (lower = more evasive) ---
    def score_kitnet(df: pd.DataFrame) -> np.ndarray:
        return kitnet_rmse(net, df[columns].to_numpy("float64"))

    def score_fusion_max(df: pd.DataFrame) -> np.ndarray:
        rmse = kitnet_rmse(net, df[columns].to_numpy("float64"))
        pct = benign_percentile(rmse, kitnet_reference)
        tprob = timing_tree.predict_proba(df[timing_feats])[:, 1]
        return np.maximum(pct, tprob)

    # --- stochastic hill-climb, synchronous across rows ---
    def search(score_fn, name: str, out_path) -> int:
        rng = np.random.default_rng(SEED)
        best_mod = np.clip(level1_mod.copy(), clip_lo, clip_hi)
        best_df = to_repaired_raw(best_mod)
        best_score = score_fn(best_df)
        start = time.perf_counter()
        for it in range(LEVEL2_BUDGET):
            cand = best_mod.copy()
            mask = rng.random(cand.shape) < PERTURB_FRACTION
            cand = cand + mask * rng.normal(0, PERTURB_STD, cand.shape)
            cand = np.clip(cand, clip_lo, clip_hi).astype("float32")
            cand_df = to_repaired_raw(cand)
            s = score_fn(cand_df)
            better = s < best_score
            best_mod[better] = cand[better]
            best_score[better] = s[better]
            if (it + 1) % 50 == 0:
                print(f"  [{name}] query {it + 1}/{LEVEL2_BUDGET}  mean score {best_score.mean():.4f}  "
                      f"{time.perf_counter() - start:.0f}s", flush=True)
        save_set(out_path, to_repaired_raw(best_mod))
        queries = LEVEL2_BUDGET * n
        print(f"  [{name}] done. queries = {LEVEL2_BUDGET}/row x {n} rows = {queries:,}", flush=True)
        return queries

    print("\n=== Level 2 search vs KitNET score ===", flush=True)
    q_kit = search(score_kitnet, "kitnet", VS_KITNET_PATH)
    print("\n=== Level 2 search vs fusion_max score ===", flush=True)
    q_fus = search(score_fusion_max, "fusion_max", VS_FUSION_PATH)

    pd.DataFrame([
        {"target": "kitnet", "queries_per_row": LEVEL2_BUDGET, "rows": n, "total_queries": q_kit},
        {"target": "fusion_max", "queries_per_row": LEVEL2_BUDGET, "rows": n, "total_queries": q_fus},
    ]).to_csv(QUERY_PATH, index=False)
    print(f"\nSaved {VS_KITNET_PATH}, {VS_FUSION_PATH}, {QUERY_PATH}", flush=True)


if __name__ == "__main__":
    main()
