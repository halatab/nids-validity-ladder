"""Step 1: clean the CICIDS2017 MachineLearningCSV files into one parquet file.

Run from the project folder with:

    venv\\Scripts\\python.exe clean_data.py

Use --data-dir and --output to read from or save to somewhere else.

The data folder is only ever read. The one file written is the output parquet.

Each CSV is cleaned on its own before they are combined. That keeps memory use
low on a machine with little free RAM, and the result is the same as cleaning
everything at once, because the combined table gets a final duplicate check.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Listed in capture order, not alphabetical order. When the same flow appears in
# several files, the first copy is kept, so it keeps the earliest day it was seen.
CSV_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
DAY_COLUMN = "day"
DUPLICATE_COLUMN = "Fwd Header Length.1"
ORIGINAL_COLUMN = "Fwd Header Length"
BENIGN_LABEL = "BENIGN"

# The 15 classes CICIDS2017 documents, spelled as this script writes them.
EXPECTED_LABELS = {
    "BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest",
    "DoS slowloris", "FTP-Patator", "Heartbleed", "Infiltration", "PortScan",
    "SSH-Patator", "Web Attack - Brute Force", "Web Attack - Sql Injection",
    "Web Attack - XSS",
}


def clean_labels(labels: pd.Series) -> pd.Series:
    """Replace broken characters with '-', e.g. 'Web Attack � XSS' -> 'Web Attack - XSS'."""
    return (
        labels.str.replace(r"[^\x20-\x7E]+", "-", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def clean_file(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load one CSV and apply every cleaning step that works on a single file."""
    # Strict UTF-8: a file in some other encoding stops the run with an error
    # instead of quietly producing garbled labels.
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    stats = {"file": path.name, "raw_rows": len(df)}

    df.columns = df.columns.str.strip()

    # Only drop the repeated column once we know it holds no unique information.
    if not df[DUPLICATE_COLUMN].equals(df[ORIGINAL_COLUMN]):
        raise ValueError(f"{path.name}: {DUPLICATE_COLUMN} differs from {ORIGINAL_COLUMN}")
    df = df.drop(columns=DUPLICATE_COLUMN)

    float_cols = df.select_dtypes("float").columns
    stats["inf_values"] = int(np.isinf(df[float_cols].to_numpy()).sum())
    df[float_cols] = df[float_cols].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna()
    stats["rows_dropped_nan_inf"] = before - len(df)

    df["Label"] = clean_labels(df["Label"])

    before = len(df)
    df = df.drop_duplicates()
    stats["rows_dropped_duplicate"] = before - len(df)
    stats["rows_kept"] = len(df)

    # For splitting data by day only. Never use it as a model feature: a model
    # would learn which attacks happened on which day, not what attacks look like.
    df[DAY_COLUMN] = path.name.split("-")[0]
    return df, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the CICIDS2017 CSV files.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("cicids2017_clean.parquet"))
    args = parser.parse_args()

    frames, all_stats = [], []
    for name in CSV_FILES:
        path = args.data_dir / name
        print(f"Cleaning {path.name} ...", flush=True)
        df, stats = clean_file(path)
        frames.append(df)
        all_stats.append(stats)

    print("\nCombining files ...", flush=True)
    data = pd.concat(frames, ignore_index=True)
    frames.clear()

    # The same flow can appear in more than one file, so check again across files.
    # The day is left out of the comparison, or these copies would look different.
    before = len(data)
    data = data.drop_duplicates(subset=data.columns.drop(DAY_COLUMN), ignore_index=True)
    cross_file_duplicates = before - len(data)

    unexpected = set(data["Label"].unique()) - EXPECTED_LABELS
    if unexpected:
        raise ValueError(f"Unexpected labels after cleaning: {sorted(unexpected)}")

    data["is_attack"] = (data["Label"] != BENIGN_LABEL).astype("int8")

    data.to_parquet(args.output, index=False)

    pd.set_option("display.width", 140)
    print("\n=== Rows per file ===")
    print(pd.DataFrame(all_stats).to_string(index=False))

    raw_rows = sum(s["raw_rows"] for s in all_stats)
    print(f"\nRaw rows:                   {raw_rows:,}")
    print(f"Dropped (NaN/inf):          {sum(s['rows_dropped_nan_inf'] for s in all_stats):,}")
    print(f"Dropped (same-file dupes):  {sum(s['rows_dropped_duplicate'] for s in all_stats):,}")
    print(f"Dropped (cross-file dupes): {cross_file_duplicates:,}")
    print(f"Final rows:                 {len(data):,}")

    print(f"\n=== Shape (rows, columns) ===\n{data.shape}")

    counts = data["Label"].value_counts()
    print("\n=== Label counts ===")
    print(pd.DataFrame({"count": counts, "percent": (counts / len(data) * 100).round(4)}).to_string())

    print("\n=== is_attack counts (0 = benign, 1 = attack) ===")
    print(data["is_attack"].value_counts().sort_index().to_string())

    print("\n=== Rows per day ===")
    print(data.groupby(DAY_COLUMN, sort=False)["is_attack"].agg(rows="size", attacks="sum").to_string())

    size_mb = args.output.stat().st_size / 1024**2
    print(f"\nSaved {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
