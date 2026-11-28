"""Stage B2: a NEW score-based (Level 2) attacker aimed at the IMPROVED fusion.

Same method as step8b_level2_search, but the queried score is the improved logistic
fusion instead of KitNET / fusion_max: 200 queries per row, the same fixed 10,015-row
sample, start from the Level 1 generator output, repair every candidate before it is
scored, keep the better candidate (lower fused score = more evasive). The 43 modifiable
features are the only ones perturbed, so repair keeps the 34 functional features
bit-identical. Both frozen files are checksum-gated first.
"""

import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch

from step6_checks import any_violation
from step6_config import FUNCTIONAL_FEATURES, SPLIT_DIR
from step6b_train_gan import Generator
from step6e_repair import repair
from step8_adaptive_config import ADAPTIVE_DIR, LEVEL2_BUDGET, SEED

from impB_common import OUT_DIR, improved_fused, improved_signals, load_frozen, verify_checksums

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

SAMPLE_PATH = ADAPTIVE_DIR / "level2_sample_row_ids.parquet"
OUT_SET = OUT_DIR / "impB_level2_vs_improved.parquet"
QUERY_PATH = OUT_DIR / "impB2_query_counts.csv"
VALIDITY_PATH = OUT_DIR / "impB2_validity.csv"
PERTURB_FRACTION = 0.3
PERTURB_STD = 0.1


def main() -> None:
    verify_checksums()
    imp, _ = load_frozen()
    meta_blob = joblib.load(ADAPTIVE_DIR / "level1_meta.joblib")
    columns = meta_blob["columns"]
    mod_idx = meta_blob["mod_idx"]
    full_lo, full_span = meta_blob["full_lo"], meta_blob["full_span"]
    clip_lo = meta_blob["benign_mod_lo"].astype("float32")
    clip_hi = meta_blob["benign_mod_hi"].astype("float32")

    net = joblib.load("results/kitnet_model.joblib")

    # Rebuild the exact shared sample (same ids, sorted by row_id) and the Level 1 start.
    sample = pd.read_parquet(SAMPLE_PATH).sort_values("row_id").reset_index(drop=True)
    ids = sample["row_id"].to_numpy()
    meta = pd.read_parquet(SPLIT_DIR / "attack_test_meta.parquet")
    feat = pd.read_parquet(SPLIT_DIR / "attack_test.parquet", columns=columns)
    feat["row_id"] = meta["row_id"].to_numpy()
    feat = feat[feat["row_id"].isin(set(ids))].sort_values("row_id").reset_index(drop=True)
    if not np.array_equal(feat["row_id"].to_numpy(), ids):
        raise SystemExit("sample not aligned")
    raw_feats = feat[columns].to_numpy("float32")
    n = len(raw_feats)
    base_norm = (raw_feats - full_lo) / full_span
    print(f"Sample: {n:,} attack rows; target = improved logistic fusion", flush=True)

    torch.manual_seed(SEED)
    gen = Generator(len(mod_idx))
    gen.load_state_dict(torch.load(ADAPTIVE_DIR / "level1_generator.pt"))
    gen.eval()
    with torch.no_grad():
        noise = torch.rand(n, meta_blob["noise_dim"])
        level1_mod = torch.clamp(gen(torch.tensor(base_norm[:, mod_idx], dtype=torch.float32), noise),
                                 torch.tensor(clip_lo), torch.tensor(clip_hi)).numpy()

    def to_repaired_raw(mod_norm: np.ndarray) -> pd.DataFrame:
        raw = raw_feats.astype("float64").copy()
        raw[:, mod_idx] = mod_norm * full_span[mod_idx] + full_lo[mod_idx]
        return repair(pd.DataFrame(raw, columns=columns))

    def score_improved(df: pd.DataFrame) -> np.ndarray:
        rmse = np.empty(len(df))
        arr = df[columns].to_numpy("float64")
        for i, row in enumerate(arr):
            rmse[i] = net.execute(row)
        s1, s2, s3 = improved_signals(df, rmse, imp)
        return improved_fused(s1, s2, s3, imp)

    rng = np.random.default_rng(SEED)
    best_mod = np.clip(level1_mod.copy(), clip_lo, clip_hi)
    best_score = score_improved(to_repaired_raw(best_mod))
    start = time.perf_counter()
    for it in range(LEVEL2_BUDGET):
        cand = best_mod.copy()
        mask = rng.random(cand.shape) < PERTURB_FRACTION
        cand = cand + mask * rng.normal(0, PERTURB_STD, cand.shape)
        cand = np.clip(cand, clip_lo, clip_hi).astype("float32")
        s = score_improved(to_repaired_raw(cand))
        better = s < best_score
        best_mod[better] = cand[better]
        best_score[better] = s[better]
        if (it + 1) % 25 == 0:
            print(f"  query {it + 1}/{LEVEL2_BUDGET}  mean improved-fused {best_score.mean():.4f}  "
                  f"{time.perf_counter() - start:.0f}s", flush=True)

    final = to_repaired_raw(best_mod)
    out = pd.DataFrame({"row_id": ids, "Label": sample["Label"].to_numpy()})
    out[columns] = final[columns].to_numpy()
    out.to_parquet(OUT_SET, index=False)

    passes = ~any_violation(final[columns])
    func_same = bool(np.array_equal(final[FUNCTIONAL_FEATURES].to_numpy(),
                                    feat[FUNCTIONAL_FEATURES].to_numpy()))
    queries = LEVEL2_BUDGET * n
    pd.DataFrame([{"target": "improved_fusion", "queries_per_row": LEVEL2_BUDGET, "rows": n,
                   "total_queries": queries}]).to_csv(QUERY_PATH, index=False)
    pd.DataFrame([{"condition": "level2_vs_improved", "pass_rate": round(float(passes.mean()), 5),
                   "n_valid": int(passes.sum()), "functional_identical": func_same}]).to_csv(VALIDITY_PATH, index=False)
    print(f"\nqueries used = {LEVEL2_BUDGET}/row x {n} rows = {queries:,}")
    print(f"validity pass rate = {passes.mean() * 100:.2f}%  functional_identical = {func_same}")
    print(f"Saved {OUT_SET.name}, {QUERY_PATH.name}, {VALIDITY_PATH.name}")


if __name__ == "__main__":
    main()
