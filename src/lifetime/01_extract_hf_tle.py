from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DECAY_FILE = BASE_DIR / "data" / "raw" / "orbital_decay_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "raw" / "hf_tle"

HF_REPO = "juliensimon/space-track-tle-history"

# Start with True while developing.
# Change to False when you want the full historical range.
USE_LEO_ONLY = True

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD OBJECT LIST
# --------------------------------------------------

decay = pd.read_csv(DECAY_FILE)

decay["launch_date"] = pd.to_datetime(
    decay["launch_date"],
    errors="coerce"
)

decay["decay_date"] = pd.to_datetime(
    decay["decay_date"],
    errors="coerce"
)

# Only objects with known decay dates
decay = decay.dropna(
    subset=["norad_id", "launch_date", "decay_date"]
)

if USE_LEO_ONLY and "is_leo" in decay.columns:
    decay = decay[decay["is_leo"] == True]

norad_ids = set(
    decay["norad_id"]
    .astype(int)
    .tolist()
)

print(f"Objects selected: {len(norad_ids):,}")

# --------------------------------------------------
# DETERMINE YEARS REQUIRED
# --------------------------------------------------

start_year = decay["launch_date"].dt.year.min()
end_year = decay["decay_date"].dt.year.max()

print(f"Required years: {start_year} → {end_year}")

# --------------------------------------------------
# PROCESS YEAR BY YEAR
# --------------------------------------------------

for year in range(start_year, end_year + 1):

    print(f"\nProcessing {year}...")

    filename = f"data/tle_{year}.parquet"

    try:

        local_file = hf_hub_download(
            repo_id=HF_REPO,
            filename=filename,
            repo_type="dataset",
            local_dir=str(OUTPUT_DIR / "downloads")
        )

    except Exception as e:

        print(f"Could not download {year}: {e}")
        continue

    # Read only required columns
    table = pq.read_table(
        local_file,
        columns=[
            "norad_id",
            "epoch",
            "inclination",
            "raan",
            "eccentricity",
            "arg_perigee",
            "mean_anomaly",
            "mean_motion",
            "mean_motion_dot",
            "bstar",
            "altitude_km"
        ],
        filters=[
            ("norad_id", "in", list(norad_ids))
        ]
    )

    df = table.to_pandas()

    if df.empty:
        print("No matching objects.")
        continue

    output_file = (
        OUTPUT_DIR /
        f"tle_{year}_selected.parquet"
    )

    df.to_parquet(
        output_file,
        index=False
    )

    print(
        f"Saved {len(df):,} snapshots → "
        f"{output_file}"
    )

print("\nHF extraction complete.")