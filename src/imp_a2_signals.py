"""Stage A2: the three signals and the validation score table.

S1 = frozen KitNET scores, percentile-normalised with the frozen benign_val reference.
S2 = time-only decision tree, RETRAINED on original attacks + repaired adversarial rows
     (unaware + level1) generated from timing_train_attack, same benign sample/depth.
S3 = decision tree on the 34 FUNCTIONAL features only, trained on the original attack
     and benign rows (no adversarial rows).

Then every signal is scored on the four validation conditions (benign_val, and
fusion_val_attack as original / repaired-unaware / repaired-level1) and saved as a
long table for the fusion stage. Test rows are never read.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from step3b_timing_classifier import N_BENIGN_TRAIN, RANDOM_STATE, TIMING_FEATURES, TREE_MAX_DEPTH
from step3c_timing_only_check import SIZE_BASED
from step6_config import FUNCTIONAL_FEATURES

from imp_common import (OUT_DIR, SEED, benign_percentile, feature_columns, kitnet_raw_scores,
                        kitnet_reference, read_merged_validation, read_split, read_split_meta)

TIME_ONLY = [c for c in TIMING_FEATURES if c not in SIZE_BASED]   # 20 features
S2_PATH = OUT_DIR / "imp_s2_time_only.joblib"
S3_PATH = OUT_DIR / "imp_s3_functional.joblib"
SCORES_PATH = OUT_DIR / "imp_val_scores.parquet"


def benign_sample(columns: list[str]) -> pd.DataFrame:
    """The same 200k benign_train rows (seed 42) the original trees used."""
    return read_split("benign_train", columns).sample(n=N_BENIGN_TRAIN, random_state=RANDOM_STATE)


def tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE)


def train_s2(columns: list[str]) -> DecisionTreeClassifier:
    benign = benign_sample(TIME_ONLY)[TIME_ONLY]
    attack_orig = read_split("timing_train_attack", TIME_ONLY)
    adv_u = pd.read_parquet(OUT_DIR / "imp_adv_timing_train_attack_unaware.parquet", columns=TIME_ONLY)
    adv_l = pd.read_parquet(OUT_DIR / "imp_adv_timing_train_attack_level1.parquet", columns=TIME_ONLY)
    attacks = pd.concat([attack_orig, adv_u, adv_l], ignore_index=True)
    x = pd.concat([benign, attacks], ignore_index=True)
    y = np.r_[np.zeros(len(benign), int), np.ones(len(attacks), int)]
    print(f"S2 training: {len(benign):,} benign + {len(attacks):,} attack "
          f"({len(attack_orig):,} original + {len(adv_u):,} unaware + {len(adv_l):,} level1)")
    t = tree(); t.fit(x, y)
    joblib.dump(t, S2_PATH)
    return t


def train_s3() -> DecisionTreeClassifier:
    benign = benign_sample(FUNCTIONAL_FEATURES)[FUNCTIONAL_FEATURES]
    attack = read_split("timing_train_attack", FUNCTIONAL_FEATURES)
    x = pd.concat([benign, attack], ignore_index=True)
    y = np.r_[np.zeros(len(benign), int), np.ones(len(attack), int)]
    print(f"S3 training: {len(benign):,} benign + {len(attack):,} attack (functional features only)")
    t = tree(); t.fit(x, y)
    joblib.dump(t, S3_PATH)
    return t


def main() -> None:
    columns = feature_columns()
    print("=== Train S2 (time-only, adversarial-augmented) and S3 (functional-only) ===")
    s2, s3 = train_s2(columns), train_s3()
    ref = kitnet_reference()

    # --- Assemble the four validation conditions with their feature frames --------
    mv = read_merged_validation()
    ben_ids = mv.loc[mv["split"] == "benign_val", ["row_id", "kitnet_score"]]
    fva_ids = mv.loc[mv["split"] == "fusion_val_attack", ["row_id", "kitnet_score"]]

    # benign_val features for the SAME 100k sampled rows, in the merged-table order.
    ben_feat = read_split("benign_val").assign(row_id=read_split_meta("benign_val")["row_id"].to_numpy())
    ben_feat = ben_feat.set_index("row_id").loc[ben_ids["row_id"]].reset_index()
    # fusion_val_attack original features, in the merged-table order.
    fva_feat = read_split("fusion_val_attack").assign(row_id=read_split_meta("fusion_val_attack")["row_id"].to_numpy())
    fva_feat = fva_feat.set_index("row_id").loc[fva_ids["row_id"]].reset_index()

    adv_u = pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_unaware.parquet")
    adv_l = pd.read_parquet(OUT_DIR / "imp_adv_fusion_val_attack_level1.parquet")

    conditions = []

    def add(name: str, is_attack: int, row_id, feat: pd.DataFrame, kitnet_raw: np.ndarray):
        s1 = benign_percentile(np.asarray(kitnet_raw, float), ref)
        conditions.append(pd.DataFrame({
            "row_id": np.asarray(row_id), "condition": name, "is_attack": is_attack,
            "S1": s1, "S2": s2.predict_proba(feat[TIME_ONLY])[:, 1],
            "S3": s3.predict_proba(feat[FUNCTIONAL_FEATURES])[:, 1],
        }))

    add("benign", 0, ben_ids["row_id"].to_numpy(), ben_feat, ben_ids["kitnet_score"].to_numpy())
    add("original", 1, fva_ids["row_id"].to_numpy(), fva_feat, fva_ids["kitnet_score"].to_numpy())
    print("Scoring KitNET on repaired-unaware fusion_val rows ...", flush=True)
    add("repaired_unaware", 1, adv_u["row_id"].to_numpy(), adv_u, kitnet_raw_scores(adv_u, columns))
    print("Scoring KitNET on repaired-level1 fusion_val rows ...", flush=True)
    add("repaired_level1", 1, adv_l["row_id"].to_numpy(), adv_l, kitnet_raw_scores(adv_l, columns))

    scores = pd.concat(conditions, ignore_index=True)
    scores.to_parquet(SCORES_PATH, index=False)
    print(f"\nSaved {S2_PATH.name}, {S3_PATH.name}, {SCORES_PATH.name}")
    print("\nMedian signal value per condition:")
    print(scores.groupby("condition")[["S1", "S2", "S3"]].median().round(4).to_string())
    print("\nRows per condition:")
    print(scores["condition"].value_counts().to_string())


if __name__ == "__main__":
    main()
