"""Fix the adaptive adversarial sets so the 34 functional features are exactly the
originals (undo a float normalise/denormalise round-trip), then re-repair so the
derived features stay consistent. The searched modifiable values are preserved.
This avoids re-running the 22-minute Level 2 search; the round-trip error during
scoring was ~1e-7 and does not change which candidate the search selected.
"""

import joblib
import numpy as np
import pandas as pd

from step6_checks import any_violation
from step6_config import FUNCTIONAL_FEATURES, SPLIT_DIR
from step6e_repair import repair
from step8_adaptive_config import ADAPTIVE_DIR

SETS = ["level1_adversarial", "level2_vs_kitnet", "level2_vs_fusionmax"]


def main() -> None:
    columns = joblib.load(ADAPTIVE_DIR / "level1_meta.joblib")["columns"]
    om = pd.read_parquet(SPLIT_DIR / "attack_test_meta.parquet")
    of = pd.read_parquet(SPLIT_DIR / "attack_test.parquet", columns=columns)
    of["row_id"] = om["row_id"].to_numpy()
    orig = of.set_index("row_id")

    for name in SETS:
        path = ADAPTIVE_DIR / f"{name}.parquet"
        df = pd.read_parquet(path)
        exact_functional = orig.loc[df["row_id"], FUNCTIONAL_FEATURES].to_numpy()
        df[FUNCTIONAL_FEATURES] = exact_functional          # restore exact originals
        repaired = repair(df[columns])                      # recompute derived from exact functional
        df[columns] = repaired[columns].to_numpy()

        same = np.allclose(df[FUNCTIONAL_FEATURES].to_numpy(), exact_functional)
        passes = (~any_violation(df[columns])).mean()
        print(f"{name}: functional identical {same}, checker pass {passes * 100:.2f}%")
        df.to_parquet(path, index=False)


if __name__ == "__main__":
    main()
