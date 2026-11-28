"""Step 5A/B: write the threat-model note and train the attacker's surrogate IDS.

Run from the project folder.

The surrogate stands in for the real IDS the attacker cannot see inside. The
attacker trains it on its OWN data (a benign sample plus its own attack rows) and
queries only this surrogate while building the evasion generator. It never touches
our KitNET, timing or fusion models, and never touches any test row.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from step6_config import (
    EVASION_DIR,
    N_BENIGN_ATTACKER,
    SEED,
    SPLIT_DIR,
    validate_feature_lists,
)

SURROGATE_PATH = EVASION_DIR / "surrogate_rf.joblib"
README_PATH = EVASION_DIR / "README_threat_model.md"

README_TEXT = """# Idealized evasion study: threat model

This folder holds an idealized (white-box-attacker-favourable) evasion experiment.
It reproduces the restricted-modification idea of IDSGAN (Lin, Shi, Xue,
arXiv:1809.02077), re-implemented from the paper because no official code was found.

## Threat model: black-box

* The attacker does NOT see our detectors. It has no access to the KitNET model,
  the timing classifier, the fusion model, their scores, their thresholds, or their
  code.
* The attacker has its OWN data: a sample of benign flows plus its own attack flows
  (our `timing_train_attack` split). From these it trains a SURROGATE detector
  (`surrogate_rf.joblib`) that imitates a target IDS.
* The attacker tunes its evasion generator only against this surrogate.
* NO test rows are used to train the surrogate or the generator. Test attack rows
  are only fed through the finished generator at generation time (inference), the
  same way an attacker would perturb the traffic it wants to send.

## Why this is "idealized"

The attacker is allowed to reshape non-functional features directly in feature
space and to clip them into the benign range. A real attacker must achieve those
feature values by actually changing packets, which is harder and may be impossible
for some features. Step 6 filters physically impossible rows; the rejection rate is
reported as a result rather than hidden by repairing the rows.

## Files

* `surrogate_rf.joblib`   the attacker's stand-in IDS (random forest)
* `generator.pt`          the trained evasion generator (idealized)
* `training_log.csv`      per-epoch GAN losses and surrogate evasion rate
* `adversarial_idealized.parquet`  perturbed test-split attack rows, with row_id
"""


def load_attacker_data(features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Benign sample (100k, seed 42) + the attacker's own attack rows."""
    benign = pd.read_parquet(SPLIT_DIR / "benign_train.parquet", columns=features)
    benign = benign.sample(n=N_BENIGN_ATTACKER, random_state=SEED)
    attack = pd.read_parquet(SPLIT_DIR / "timing_train_attack.parquet", columns=features)
    x = pd.concat([benign, attack], ignore_index=True)
    y = np.r_[np.zeros(len(benign), dtype=int), np.ones(len(attack), dtype=int)]
    return x, y


def main() -> None:
    EVASION_DIR.mkdir(parents=True, exist_ok=True)
    README_PATH.write_text(README_TEXT)
    print(f"Wrote {README_PATH}")

    features = validate_feature_lists()
    print(f"Feature lists valid: {len(features)} columns partitioned into "
          f"modifiable + functional")

    x, y = load_attacker_data(features)
    print(f"Attacker data: {len(x):,} rows ({(y == 0).sum():,} benign, {(y == 1).sum():,} attack)")

    # A small, fast forest is enough to stand in for a target IDS.
    surrogate = RandomForestClassifier(
        n_estimators=100, max_depth=20, n_jobs=-1, random_state=SEED, class_weight="balanced"
    )
    surrogate.fit(x, y)
    surrogate.feature_names_in_ = np.array(features)  # lock the expected column order

    train_proba = surrogate.predict_proba(x)[:, 1]
    print(f"Surrogate train ROC-AUC: {roc_auc_score(y, train_proba):.4f}")
    print(f"Surrogate train detection on attacks (proba>=0.5): {(train_proba[y == 1] >= 0.5).mean():.4f}")

    joblib.dump(surrogate, SURROGATE_PATH)
    print(f"Saved {SURROGATE_PATH}")


if __name__ == "__main__":
    main()
