"""Shared paths/constants for the KitNET-aware adaptive attacker (user's Step 7)."""

from pathlib import Path

ADAPTIVE_DIR = Path("results/evasion_adaptive")
EVASION_DIR = Path("results/evasion")

SEED = 42
N_BENIGN = 100_000           # attacker benign sample size (AE and GAN reference)
LEVEL2_SAMPLE = 10_000       # attack_test rows searched in Level 2
LEVEL2_BUDGET = 200          # score queries per row per target
RARE_FLOOR = 5               # keep at least this many rows of each attack type if available

# Frozen real detectors (read-only; never retrained here).
FROZEN_PATH = Path("results/fusion_frozen.joblib")
FROZEN_HASH_PATH = Path("results/fusion_frozen.sha256")
KITNET_MODEL = Path("results/kitnet_model.joblib")
TIME_ONLY_MODEL = Path("results/timing_time_only_model.joblib")
FLOW_STATS_MODEL = Path("results/flow_statistics_model.joblib")
MERGED_PATH = Path("results/merged_scores.parquet")
SURROGATE_PATH = EVASION_DIR / "surrogate_rf.joblib"
