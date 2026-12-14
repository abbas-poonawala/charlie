"""
Diagnostic: does the norad_id % 5 split segregate train/test by era?

Run this against master_dataset.parquet (needs norad_id + either
launch_date or epoch). It reports the launch-year (or epoch-year)
distribution for train vs test and a couple of summary stats/tests
so you can see directly whether the report's "old vs new satellites"
story holds up, instead of assuming either way.

Usage:
    python verify_era_split.py /path/to/master_dataset.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats


def main(input_path):

    input_path = Path(input_path)
    pf = pq.ParquetFile(input_path)
    available = set(pf.schema_arrow.names)

    # Prefer launch_date (fixed per-satellite); fall back to epoch
    # (per-row, but still tells us what era of data each split covers).
    era_col = "launch_date" if "launch_date" in available else "epoch"

    needed = {"norad_id", era_col}
    if not needed.issubset(available):
        raise RuntimeError(
            f"Need columns {needed}, found {available & needed}. "
            f"Available columns: {sorted(available)}"
        )

    print(f"Using '{era_col}' as the era column.\n")

    rows = []
    for batch in pf.iter_batches(batch_size=500_000, columns=["norad_id", era_col]):
        df = batch.to_pandas()
        df["norad_id"] = pd.to_numeric(df["norad_id"], errors="coerce")
        df[era_col] = pd.to_datetime(df[era_col], errors="coerce", utc=True)
        df = df.dropna(subset=["norad_id", era_col])
        rows.append(df)

    df = pd.concat(rows, ignore_index=True)
    df["is_test"] = (df["norad_id"].astype("int64") % 5) == 0
    df["year"] = df[era_col].dt.year

    # If using launch_date, dedupe to one row per satellite so each
    # satellite counts once, not once per TLE row.
    if era_col == "launch_date":
        df = df.drop_duplicates(subset=["norad_id"])

    train_years = df.loc[~df["is_test"], "year"]
    test_years = df.loc[df["is_test"], "year"]

    print(f"Train: n={len(train_years):,}  "
          f"mean={train_years.mean():.1f}  median={train_years.median():.0f}  "
          f"std={train_years.std():.1f}")
    print(f"Test:  n={len(test_years):,}  "
          f"mean={test_years.mean():.1f}  median={test_years.median():.0f}  "
          f"std={test_years.std():.1f}")

    ks_stat, ks_p = stats.ks_2samp(train_years, test_years)
    print(f"\nKS test (train vs test year distributions): "
          f"statistic={ks_stat:.4f}, p={ks_p:.4g}")

    print("\nDecade breakdown (% of each split):")
    decade = (df["year"] // 10 * 10).astype(int)
    table = pd.crosstab(decade, df["is_test"], normalize="columns") * 100
    table.columns = ["train_%", "test_%"]
    print(table.round(1))

    print(
        "\nInterpretation: if train_% and test_% tracks closely across "
        "decades (and the KS p-value is not tiny), the split is NOT "
        "meaningfully era-segregated -- the report's stated root cause "
        "doesn't hold, and the real driver is elsewhere (F10.7 leakage, "
        "quantile-crossing, or router error)."
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python verify_era_split.py /path/to/master_dataset.parquet")
        sys.exit(1)
    main(sys.argv[1])