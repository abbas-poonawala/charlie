from pathlib import Path
import pandas as pd
import numpy as np
import gc


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent.parent / "data" / "raw"

DECAY_FILE = BASE / "orbital_decay_dataset.csv"
TLE_DIR = BASE / "hf_tle"
DISCOS_FILE = BASE / "discos" / "discos_objects.csv"
OMNI_FILE = BASE / "omni" / "omni_daily.csv"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "master_dataset.parquet"

# Temporary yearly files
TEMP_DIR = OUTPUT_DIR / "master_chunks"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD ORBITAL DECAY DATASET
# ============================================================

print("Loading orbital decay dataset...")

decay = pd.read_csv(DECAY_FILE)

decay.columns = (
    decay.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("Decay columns:")
print(decay.columns.tolist())


# ------------------------------------------------------------
# Standardize NORAD ID
# ------------------------------------------------------------

decay["norad_id"] = pd.to_numeric(
    decay["norad_id"],
    errors="coerce"
)

decay = decay.dropna(
    subset=["norad_id"]
)

decay["norad_id"] = (
    decay["norad_id"]
    .astype("int64")
)


# ------------------------------------------------------------
# Dates
# ------------------------------------------------------------

decay["launch_date"] = pd.to_datetime(
    decay["launch_date"],
    errors="coerce",
    utc=True
)

decay["decay_date"] = pd.to_datetime(
    decay["decay_date"],
    errors="coerce",
    utc=True
)


# ============================================================
# 2. CALCULATE TARGET
# ============================================================

print("Creating lifetime target...")

decay["lifetime_days"] = (
    decay["decay_date"] -
    decay["launch_date"]
).dt.total_seconds() / 86400

decay.loc[
    decay["lifetime_days"] <= 0,
    "lifetime_days"
] = np.nan


# ============================================================
# 3. PREPARE DECAY LOOKUP
# ============================================================

decay_columns = [
    "norad_id",
    "launch_date",
    "decay_date",
    "lifetime_days"
]

decay_columns = [
    col for col in decay_columns
    if col in decay.columns
]

decay_lookup = (
    decay[decay_columns]
    .drop_duplicates(subset=["norad_id"])
    .copy()
)

valid_ids = set(
    decay_lookup["norad_id"].unique()
)

print(
    f"Decay objects available: {len(valid_ids):,}"
)


# ============================================================
# 4. LOAD DISCOS
# ============================================================

discos = None

if DISCOS_FILE.exists():

    print("\nLoading DISCOS...")

    discos = pd.read_csv(
        DISCOS_FILE
    )

    discos.columns = (
        discos.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    if "norad_id" in discos.columns:

        discos["norad_id"] = pd.to_numeric(
            discos["norad_id"],
            errors="coerce"
        )

        discos = discos.dropna(
            subset=["norad_id"]
        )

        discos["norad_id"] = (
            discos["norad_id"]
            .astype("int64")
        )

        discos = discos.drop_duplicates(
            subset=["norad_id"]
        )

        print(
            f"DISCOS objects: {len(discos):,}"
        )

    else:

        print(
            "WARNING: DISCOS file has no norad_id."
        )

        discos = None

else:

    print(
        "\nWARNING: DISCOS file not found."
    )


# ============================================================
# 5. LOAD NASA OMNI
# ============================================================

omni = None

if OMNI_FILE.exists():

    print("\nLoading NASA OMNI...")

    omni = pd.read_csv(
        OMNI_FILE
    )

    omni.columns = (
        omni.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    possible_dates = [
        "timestamp",
        "datetime",
        "date",
        "time"
    ]

    omni_date_column = None

    for column in possible_dates:

        if column in omni.columns:

            omni_date_column = column
            break

    if omni_date_column is None:

        raise ValueError(
            "Could not find a timestamp column "
            "in the OMNI dataset."
        )

    omni["timestamp"] = pd.to_datetime(
        omni[omni_date_column],
        errors="coerce",
        utc=True
    )

    omni = omni.dropna(
        subset=["timestamp"]
    )

    omni = omni.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    print(
        f"NASA OMNI rows: {len(omni):,}"
    )

else:

    print(
        "\nWARNING: NASA OMNI file not found."
    )


# ============================================================
# 6. FIND TLE FILES
# ============================================================

print(f"\nDEBUG: TLE_DIR = {TLE_DIR}")
print(f"DEBUG: TLE_DIR exists? {TLE_DIR.exists()}")

tle_files = sorted(
    TLE_DIR.glob("tle_*_selected.parquet")
)

print(f"DEBUG: Found {len(tle_files)} TLE files")
if tle_files:
    print(f"First file: {tle_files[0]}")

# ============================================================
# 7. PROCESS EACH YEAR SEPARATELY
# ============================================================

chunk_files = []

for file_number, file in enumerate(tle_files, start=1):

    print()
    print("=" * 70)
    print(
        f"Processing TLE file "
        f"{file_number}/{len(tle_files)}: {file.name}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Read one year
    # --------------------------------------------------------

    tle = pd.read_parquet(file)

    print(
        f"Loaded {len(tle):,} TLE rows."
    )

    # --------------------------------------------------------
    # Clean columns
    # --------------------------------------------------------

    tle.columns = (
        tle.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    tle["norad_id"] = pd.to_numeric(
        tle["norad_id"],
        errors="coerce"
    )

    tle = tle.dropna(
        subset=["norad_id"]
    )

    tle["norad_id"] = (
        tle["norad_id"]
        .astype("int64")
    )

    tle["epoch"] = pd.to_datetime(
        tle["epoch"],
        errors="coerce",
        utc=True
    )

    tle = tle.dropna(
        subset=["epoch"]
    )

    # --------------------------------------------------------
    # Keep only objects in decay dataset
    # --------------------------------------------------------

    tle = tle[
        tle["norad_id"].isin(valid_ids)
    ].copy()

    print(
        f"Matching TLE rows: {len(tle):,}"
    )

    if tle.empty:

        print(
            "No matching TLE rows. Skipping."
        )

        del tle
        gc.collect()

        continue

    # --------------------------------------------------------
    # Join decay information
    # --------------------------------------------------------

    master = tle.merge(
        decay_lookup,
        on="norad_id",
        how="inner"
    )

    del tle
    gc.collect()

    # --------------------------------------------------------
    # Days since launch
    # --------------------------------------------------------

    master["days_since_launch"] = (
        master["epoch"] -
        master["launch_date"]
    ).dt.total_seconds() / 86400

    # --------------------------------------------------------
    # Remaining lifetime
    # --------------------------------------------------------

    master["remaining_lifetime_days"] = (
        master["decay_date"] -
        master["epoch"]
    ).dt.total_seconds() / 86400

    # Remove snapshots after decay
    master = master[
        master["remaining_lifetime_days"] >= 0
    ].copy()

    # --------------------------------------------------------
    # DISCOS
    # --------------------------------------------------------

    if discos is not None:

        master = master.merge(
            discos,
            on="norad_id",
            how="left",
            suffixes=("", "_discos")
        )

    # --------------------------------------------------------
    # NASA OMNI
    # --------------------------------------------------------

    if omni is not None and not master.empty:

        # merge_asof requires sorting by time
        master = master.sort_values(
            "epoch"
        ).reset_index(drop=True)

        master = pd.merge_asof(
            master,
            omni,
            left_on="epoch",
            right_on="timestamp",
            direction="nearest",
            tolerance=pd.Timedelta("2D")
        )

    # --------------------------------------------------------
    # Orbital feature engineering
    # --------------------------------------------------------

    if (
        "perigee_km" in master.columns and
        "apogee_km" in master.columns
    ):

        master["mean_altitude_km"] = (
            master["perigee_km"] +
            master["apogee_km"]
        ) / 2

        master["altitude_range_km"] = (
            master["apogee_km"] -
            master["perigee_km"]
        )

        EARTH_RADIUS_KM = 6378.137

        master["semi_major_axis_km"] = (
            master["mean_altitude_km"] +
            EARTH_RADIUS_KM
        )

    # --------------------------------------------------------
    # Area / mass
    # --------------------------------------------------------

    if (
        "cross_sectional_area" in master.columns and
        "mass" in master.columns
    ):

        master["area_to_mass_ratio"] = (
            master["cross_sectional_area"] /
            master["mass"]
        )

    if (
        "area_m2" in master.columns and
        "mass_kg" in master.columns
    ):

        master["area_to_mass_ratio"] = (
            master["area_m2"] /
            master["mass_kg"]
        )

    # --------------------------------------------------------
    # Sort this year's data only
    # --------------------------------------------------------

    master = master.sort_values(
        ["norad_id", "epoch"]
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # Remove duplicates within this year's chunk
    # --------------------------------------------------------

    master = master.drop_duplicates(
        subset=["norad_id", "epoch"]
    )

    # --------------------------------------------------------
    # Save temporary yearly file
    # --------------------------------------------------------

    chunk_file = (
        TEMP_DIR /
        f"master_{file.stem}.parquet"
    )

    print(
        f"Saving chunk: {chunk_file.name}"
    )

    master.to_parquet(
        chunk_file,
        index=False
    )

    chunk_files.append(
        chunk_file
    )

    print(
        f"Chunk saved: {len(master):,} rows"
    )

    # Free memory
    del master
    gc.collect()


# ============================================================
# 8. COMBINE YEARLY FILES
# ============================================================

print()
print("=" * 70)
print("Combining yearly master files...")
print("=" * 70)

if not chunk_files:

    raise RuntimeError(
        "No master chunks were created."
    )

master_parts = []

for chunk_file in chunk_files:

    print(
        f"Reading {chunk_file.name}"
    )

    part = pd.read_parquet(
        chunk_file
    )

    master_parts.append(
        part
    )

    print(
        f"  {len(part):,} rows"
    )

    del part
    gc.collect()


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------
# We do NOT concatenate all 49 million rows in pandas.
#
# Instead, create the final Parquet dataset from the yearly
# Parquet files using PyArrow.
# ------------------------------------------------------------

import pyarrow as pa
import pyarrow.parquet as pq

print("\nCreating final Parquet dataset...")

if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

try:
    # Read all chunk tables
    all_tables = []
    for chunk_file in chunk_files:
        print(f"Reading {chunk_file.name}")
        table = pq.read_table(chunk_file)
        all_tables.append(table)
        print(f"  {len(table):,} rows")

    # Build a unified schema that accommodates all types
    print("\nBuilding unified schema...")
    
    # Collect all fields and resolve type conflicts
    unified_fields = {}
    for table in all_tables:
        for field in table.schema:
            col_name = field.name
            if col_name not in unified_fields:
                unified_fields[col_name] = field.type
            else:
                # If types differ, use the "larger" type
                existing_type = unified_fields[col_name]
                new_type = field.type
                
                # Handle null type: upgrade to the other type
                if str(existing_type) == "null":
                    unified_fields[col_name] = new_type
                elif str(new_type) == "null":
                    pass  # Keep existing
                # int64 vs double: use double
                elif str(existing_type) == "int64" and str(new_type) == "double":
                    unified_fields[col_name] = new_type
                elif str(existing_type) == "double" and str(new_type) == "int64":
                    pass  # Keep double
    
    # Create unified schema
    unified_schema = pa.schema([
        pa.field(col_name, unified_fields[col_name])
        for col_name in unified_fields.keys()
    ])
    
    # Cast all tables to unified schema
    print("Normalizing schemas...")
    normalized_tables = []
    for table in all_tables:
        casted_table = table.cast(unified_schema)
        normalized_tables.append(casted_table)
    
    # Concatenate all normalized tables
    print("Concatenating all tables...")
    combined = pa.concat_tables(normalized_tables)
    
    print(f"Total rows: {len(combined):,}")
    print(f"Total columns: {combined.num_columns}")
    
    # Write the combined table
    print(f"Writing to {OUTPUT_FILE.name}...")
    pq.write_table(
        combined,
        OUTPUT_FILE,
        compression="snappy"
    )
    
    print("✓ Parquet file created successfully!")

except Exception as e:
    print(f"Error during concatenation: {e}")
    raise

# ============================================================
# 9. CLEAN TEMPORARY FILES
# ============================================================

print("\nCleaning temporary files...")

for chunk_file in chunk_files:

    try:

        chunk_file.unlink()

    except Exception as e:

        print(
            f"Could not delete {chunk_file}: {e}"
        )


try:

    TEMP_DIR.rmdir()

except Exception:

    pass


# ============================================================
# DONE
# ============================================================

print()
print("=" * 70)
print("DONE.")
print("=" * 70)

print(
    f"Saved to:\n{OUTPUT_FILE}"
)