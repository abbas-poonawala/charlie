from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "data" / "processed" / "master_dataset.parquet"

pf = pq.ParquetFile(INPUT)

cols = ["active", "epoch", "decay_date", "preddecaydate", "remaining_lifetime_days", "objectclass"]

# Read ALL batches this time, not just the first — so we don't miss sources
chunks = []
for batch in pf.iter_batches(batch_size=250_000, columns=cols):
    chunks.append(batch.to_pandas())

df = pd.concat(chunks, ignore_index=True)

for col in ["epoch", "decay_date", "preddecaydate"]:
    df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

print(f"Total rows: {len(df):,}")
print("\n--- active value counts (including NaN) ---")
print(df["active"].value_counts(dropna=False))

print("\n--- decay_date populated? ---")
print(df["decay_date"].notna().sum(), "non-null out of", len(df))

print("\n--- preddecaydate populated? ---")
print(df["preddecaydate"].notna().sum(), "non-null out of", len(df))

print("\n--- remaining_lifetime_days populated? ---")
print(df["remaining_lifetime_days"].notna().sum(), "non-null out of", len(df))

# Now the real checks, only on rows where the relevant date exists
decayed = df[df["decay_date"].notna()].copy()
decayed["check"] = (decayed["decay_date"] - decayed["epoch"]).dt.total_seconds() / 86400
print(f"\n--- Rows with decay_date: {len(decayed):,} ---")
print(decayed[["remaining_lifetime_days", "check"]].dropna().head(10))

active_pred = df[df["decay_date"].isna() & df["preddecaydate"].notna()].copy()
active_pred["check"] = (active_pred["preddecaydate"] - active_pred["epoch"]).dt.total_seconds() / 86400
print(f"\n--- Rows with no decay_date but preddecaydate: {len(active_pred):,} ---")
print(active_pred[["remaining_lifetime_days", "check"]].dropna().head(10))

# What about rows with neither?
neither = df[df["decay_date"].isna() & df["preddecaydate"].isna()]
print(f"\n--- Rows with NEITHER decay_date nor preddecaydate: {len(neither):,} ---")
print(neither["remaining_lifetime_days"].describe())