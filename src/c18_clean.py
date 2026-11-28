"""Parts B and C: map 2018 columns to the 2017 feature names and clean the data.

Run from the project folder. Reads only data2018/*.csv; writes only into results2018/.
Applies the same cleaning rules as clean_data.py: drop repeated header rows, coerce
feature columns to numeric, turn infinities into NaN, drop NaN rows and duplicates,
clean the Label text, add a binary is_attack. Keeps a row_id and a day column.
"""

import numpy as np
import pandas as pd

from c18_config import (
    BENIGN_LABEL, CLEAN_PARQUET, CSV_FILES, DATA2018_DIR, DROP_2018_COLUMNS,
    FEATURES_2017, MAP_2017_TO_2018, RESULTS2018_DIR,
)

INV_MAP = {v: k for k, v in MAP_2017_TO_2018.items()}   # 2018 -> 2017
KEEP_2018 = list(MAP_2017_TO_2018.values()) + ["Label"]
MAPPING_CSV = RESULTS2018_DIR / "c18_column_mapping.csv"
CLEAN_REPORT_CSV = RESULTS2018_DIR / "c18_clean_report.csv"


def clean_labels(labels: pd.Series) -> pd.Series:
    return (labels.astype(str)
            .str.replace(r"[^\x20-\x7E]+", "-", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def check_mapping(header: list[str]) -> None:
    missing = [c for c in MAP_2017_TO_2018.values() if c not in header]
    if missing:
        raise SystemExit(f"2018 columns expected by the mapping but absent: {missing}")
    unmapped_2017 = [f for f in FEATURES_2017 if f not in MAP_2017_TO_2018]
    dropped_2018 = [c for c in header if c not in KEEP_2018]
    print(f"Part B: all {len(MAP_2017_TO_2018)} 2017 features mapped to a 2018 column.")
    print(f"2017 features with NO 2018 equivalent: {unmapped_2017 or 'none'}")
    print(f"2018 columns dropped (not in the 77-feature set): {dropped_2018}")
    pd.DataFrame({"feature_2017": list(MAP_2017_TO_2018.keys()),
                  "column_2018": list(MAP_2017_TO_2018.values())}).to_csv(MAPPING_CSV, index=False)


def clean_file(name: str) -> tuple[pd.DataFrame, dict]:
    path = DATA2018_DIR / name
    df = pd.read_csv(path, usecols=KEEP_2018, low_memory=False)
    stats = {"file": name, "raw_rows": len(df)}

    embedded = (df["Label"] == "Label")       # repeated header rows inside the data
    stats["embedded_header_rows"] = int(embedded.sum())
    df = df[~embedded]

    df = df.rename(columns=INV_MAP)            # 2018 names -> 2017 names

    # Infinity/NaN are written as strings by CICFlowMeter-V3; make everything numeric.
    df[FEATURES_2017] = df[FEATURES_2017].replace(["Infinity", "-Infinity"], [np.inf, -np.inf])
    df[FEATURES_2017] = df[FEATURES_2017].apply(pd.to_numeric, errors="coerce")

    arr = df[FEATURES_2017].to_numpy()
    stats["inf_values"] = int(np.isinf(arr).sum())
    stats["nan_values_before_drop"] = int(np.isnan(arr).sum() + np.isinf(arr).sum())
    df[FEATURES_2017] = df[FEATURES_2017].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna(subset=FEATURES_2017)
    stats["rows_dropped_nan_inf"] = before - len(df)

    df["Label"] = clean_labels(df["Label"])
    before = len(df)
    df = df.drop_duplicates()
    stats["rows_dropped_duplicate"] = before - len(df)

    df["day"] = "-".join(name.split("-")[:3])   # e.g. "Thursday-15-02" (two Thursdays exist)
    stats["rows_kept"] = len(df)
    return df, stats


def main() -> None:
    RESULTS2018_DIR.mkdir(parents=True, exist_ok=True)
    header = pd.read_csv(DATA2018_DIR / CSV_FILES[0], nrows=0).columns.tolist()
    print(f"Part A: {len(header)} columns per file; dropping {DROP_2018_COLUMNS}\n")
    check_mapping(header)

    frames, all_stats = [], []
    for name in CSV_FILES:
        print(f"\nCleaning {name} ...", flush=True)
        df, stats = clean_file(name)
        frames.append(df)
        all_stats.append(stats)

    data = pd.concat(frames, ignore_index=True)
    frames.clear()                              # free the per-file frames before dedup
    before = len(data)
    # Exact-duplicate removal on features+Label, same as clean_data.py, but via a
    # per-row hash so the 77-column group index does not exhaust RAM on the larger
    # 4-file concat. hash_pandas_object is exact for identical float64 bit patterns;
    # 64-bit collision probability over ~n rows is ~n^2/2^64 (negligible here).
    keep_mask = ~pd.util.hash_pandas_object(
        data[FEATURES_2017 + ["Label"]], index=False).duplicated(keep="first").to_numpy()
    data = data[keep_mask].reset_index(drop=True)
    cross_file_dups = before - len(data)

    data["is_attack"] = (data["Label"] != BENIGN_LABEL).astype("int8")
    data["row_id"] = np.arange(len(data), dtype="int64")
    data = data[FEATURES_2017 + ["Label", "is_attack", "day", "row_id"]]
    data.to_parquet(CLEAN_PARQUET, index=False)

    report = pd.DataFrame(all_stats)
    report.to_csv(CLEAN_REPORT_CSV, index=False)
    print("\n=== Per-file cleaning report ===")
    print(report.to_string(index=False))
    print(f"\nCross-file duplicates dropped: {cross_file_dups:,}")
    print(f"Final shape: {data.shape}")
    print("\n=== Label counts (final) ===")
    print(data["Label"].value_counts().to_string())
    print("\n=== is_attack (0=benign,1=attack) ===")
    print(data["is_attack"].value_counts().sort_index().to_string())
    print("\n=== Rows per day ===")
    print(data.groupby("day")["is_attack"].agg(rows="size", attacks="sum").to_string())
    print(f"\nSaved {CLEAN_PARQUET} ({CLEAN_PARQUET.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
