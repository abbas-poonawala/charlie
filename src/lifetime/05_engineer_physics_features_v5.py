from pathlib import Path
import gc

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import pymsis


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

INPUT = (
    BASE
    / "data"
    / "processed"
    / "master_dataset.parquet"
)

OUTPUT = (
    BASE
    / "data"
    / "processed"
    / "master_ml_features.parquet"
)

BATCH_SIZE = 250_000

MU_EARTH = 398600.4418          # km^3/s^2
EARTH_RADIUS_KM = 6378.137
CD_DRAG_COEFFICIENT = 2.2       # standard assumption for compact satellites


# ============================================================
# NEW: columns we want consistent global encodings for
# (unchanged from v4)
# ============================================================

CATEGORICAL_COLUMNS = [
    "objectclass",
    "shape",
]

PHYSICAL_MEASUREMENT_COLUMNS = [
    "mass",
    "width",
    "height",
    "depth",
    "diameter",
    "span",
    "xsectmax",
    "xsectmin",
    "xsectavg",
]


# ============================================================
# HELPERS (unchanged from v4)
# ============================================================

def numeric(df, column):

    if column not in df.columns:
        return None

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def solar_cycle_phase(year_decimal):

    cycle_length = 11.0
    cycle_start = 2020.0

    phase = ((year_decimal - cycle_start) % cycle_length) / cycle_length

    return np.clip(phase, 0, 1)


def discover_category_maps(input_path, columns):

    print(
        "\nDiscovering global category values for: "
        f"{', '.join(columns)}"
    )

    pf = pq.ParquetFile(input_path)

    available = set(pf.schema_arrow.names)

    columns = [
        c for c in columns
        if c in available
    ]

    if not columns:

        print("  None of the requested categorical columns exist. Skipping.")

        return {}

    unique_values = {
        column: set()
        for column in columns
    }

    for batch in pf.iter_batches(
        batch_size=500_000,
        columns=columns
    ):

        df = batch.to_pandas()

        for column in columns:

            values = (
                df[column]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
            )

            unique_values[column].update(values)

    category_maps = {}

    for column, values in unique_values.items():

        sorted_values = sorted(values)

        mapping = {
            value: index
            for index, value in enumerate(sorted_values)
        }

        category_maps[column] = mapping

        print(
            f"  {column}: {len(sorted_values)} unique values -> "
            f"codes 0..{len(sorted_values) - 1} (missing/unseen = -1)"
        )

    return category_maps


# ============================================================
# NEW: F10.7 81-day rolling average calendar
#
# pymsis wants f107a = the true 81-day centered average, not a
# 7-day local proxy. F10.7 is a single daily value shared across
# every satellite on that date, so we don't need a rolling window
# over raw rows (which was the v3 bug - row order isn't date
# order once the file has multiple objects interleaved). Instead:
# build ONE row per calendar date, across the whole file, then
# roll over that clean daily series.
# ============================================================

def build_f107_calendar(input_path):

    print(
        "\nBuilding global F10.7 81-day average calendar..."
    )

    pf = pq.ParquetFile(input_path)

    available = set(pf.schema_arrow.names)

    if not {"epoch", "f107_sfu"}.issubset(available):

        print("  epoch or f107_sfu missing - skipping F10.7 calendar.")

        return None

    daily_values = {}

    for batch in pf.iter_batches(
        batch_size=500_000,
        columns=["epoch", "f107_sfu"]
    ):

        df = batch.to_pandas()

        df["epoch"] = pd.to_datetime(
            df["epoch"], errors="coerce", utc=True
        )

        df["f107_sfu"] = pd.to_numeric(
            df["f107_sfu"], errors="coerce"
        )

        df = df.dropna(subset=["epoch", "f107_sfu"])

        if len(df) == 0:
            continue

        df["date"] = df["epoch"].dt.date

        # one representative value per date (F10.7 is a daily index,
        # so all rows sharing a date should already agree)
        grouped = df.groupby("date")["f107_sfu"].first()

        for date, value in grouped.items():

            if date not in daily_values:
                daily_values[date] = value

    if not daily_values:

        print("  No valid epoch/F10.7 pairs found - skipping.")

        return None

    calendar = pd.Series(daily_values).sort_index()
    calendar.index = pd.to_datetime(calendar.index)

    # reindex to a continuous daily range and fill small gaps so the
    # rolling window isn't broken by missing days
    full_range = pd.date_range(
        calendar.index.min(),
        calendar.index.max(),
        freq="D"
    )

    calendar = calendar.reindex(full_range).ffill().bfill()

    f107a = calendar.rolling(
        window=81,
        center=True,
        min_periods=1
    ).mean()

    f107_prev_day = calendar.shift(1).bfill()

    result = pd.DataFrame({
        "f107_81day_avg": f107a,
        "f107_prev_day": f107_prev_day,
    })

    print(
        f"  Calendar spans {result.index.min().date()} to "
        f"{result.index.max().date()} ({len(result)} days)"
    )

    return result


# ============================================================
# NEW: two-body position propagation (mean elements -> geodetic)
#
# We don't have raw TLE lines or lat/lon in this dataset, only
# mean orbital elements. This is a two-body Kepler approximation
# (no J2/drag perturbation terms) - good enough to feed pymsis a
# reasonable sub-satellite position, but not SGP4-grade precision.
# That's an honest tradeoff given what's actually available.
# ============================================================

def solve_kepler_equation(mean_anomaly_rad, eccentricity, tol=1e-8, max_iter=50):

    E = np.asarray(mean_anomaly_rad, dtype=float).copy()

    for _ in range(max_iter):

        delta = (
            (E - eccentricity * np.sin(E) - mean_anomaly_rad)
            / (1 - eccentricity * np.cos(E))
        )

        E = E - delta

        if np.nanmax(np.abs(delta)) < tol:
            break

    return E


def gmst_radians(epoch_utc):
    """Vectorized Greenwich Mean Sidereal Time, from a UTC datetime Series or array."""

    epoch_series = pd.Series(epoch_utc)

    # tz-naive int64 nanoseconds since unix epoch
    if epoch_series.dt.tz is not None:
        epoch_series = epoch_series.dt.tz_convert("UTC").dt.tz_localize(None)

    nanos = epoch_series.astype("int64").to_numpy()

    jd = (nanos / 1e9) / 86400.0 + 2440587.5  # unix epoch -> Julian Date

    T = (jd - 2451545.0) / 36525.0

    gmst_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * T ** 2
    )

    return np.radians(np.mod(gmst_deg, 360.0))


def compute_geodetic_position(df):
    """
    Given semi_major_axis_km, eccentricity, inclination, raan,
    arg_perigee, mean_anomaly, epoch -> approximate geodetic
    lat/lon/alt at that epoch via two-body propagation.
    """

    required = {
        "semi_major_axis_km", "eccentricity", "inclination",
        "raan", "arg_perigee", "mean_anomaly", "epoch"
    }

    if not required.issubset(df.columns):

        return (
            pd.Series(np.nan, index=df.index),
            pd.Series(np.nan, index=df.index),
            pd.Series(np.nan, index=df.index),
        )

    a = df["semi_major_axis_km"].to_numpy(dtype=float)
    e = df["eccentricity"].to_numpy(dtype=float)
    i = np.radians(df["inclination"].to_numpy(dtype=float))
    raan = np.radians(df["raan"].to_numpy(dtype=float))
    argp = np.radians(df["arg_perigee"].to_numpy(dtype=float))
    M = np.radians(df["mean_anomaly"].to_numpy(dtype=float))

    valid = (
        np.isfinite(a) & np.isfinite(e) & np.isfinite(i)
        & np.isfinite(raan) & np.isfinite(argp) & np.isfinite(M)
        & (a > 0) & (e >= 0) & (e < 1)
    )

    lat = np.full(len(df), np.nan)
    lon = np.full(len(df), np.nan)
    alt = np.full(len(df), np.nan)

    if valid.sum() == 0:

        return (
            pd.Series(lat, index=df.index),
            pd.Series(lon, index=df.index),
            pd.Series(alt, index=df.index),
        )

    a_v, e_v, i_v, raan_v, argp_v, M_v = (
        a[valid], e[valid], i[valid], raan[valid], argp[valid], M[valid]
    )

    E = solve_kepler_equation(M_v, e_v)

    nu = 2 * np.arctan2(
        np.sqrt(1 + e_v) * np.sin(E / 2),
        np.sqrt(1 - e_v) * np.cos(E / 2)
    )

    r = a_v * (1 - e_v * np.cos(E))

    x_pf = r * np.cos(nu)
    y_pf = r * np.sin(nu)

    cos_O, sin_O = np.cos(raan_v), np.sin(raan_v)
    cos_i, sin_i = np.cos(i_v), np.sin(i_v)
    cos_w, sin_w = np.cos(argp_v), np.sin(argp_v)

    x = (
        (cos_O * cos_w - sin_O * sin_w * cos_i) * x_pf
        + (-cos_O * sin_w - sin_O * cos_w * cos_i) * y_pf
    )

    y = (
        (sin_O * cos_w + cos_O * sin_w * cos_i) * x_pf
        + (-sin_O * sin_w + cos_O * cos_w * cos_i) * y_pf
    )

    z = (sin_w * sin_i) * x_pf + (cos_w * sin_i) * y_pf

    epoch_valid = df["epoch"].to_numpy()[valid]

    theta = gmst_radians(epoch_valid)

    x_ecef = x * np.cos(theta) + y * np.sin(theta)
    y_ecef = -x * np.sin(theta) + y * np.cos(theta)
    z_ecef = z

    lon_v = np.degrees(np.arctan2(y_ecef, x_ecef))

    r_xy = np.sqrt(x_ecef ** 2 + y_ecef ** 2)

    lat_v = np.degrees(np.arctan2(z_ecef, r_xy))

    alt_v = (
        np.sqrt(x_ecef ** 2 + y_ecef ** 2 + z_ecef ** 2)
        - EARTH_RADIUS_KM
    )

    lat[valid] = lat_v
    lon[valid] = lon_v
    alt[valid] = alt_v

    return (
        pd.Series(lat, index=df.index),
        pd.Series(lon, index=df.index),
        pd.Series(alt, index=df.index),
    )


# ============================================================
# NEW: real pymsis atmospheric density
# ============================================================

def compute_msis_density(df, f107_calendar):

    n = len(df)

    density = np.full(n, np.nan)

    required = {"sat_lat_deg", "sat_lon_deg", "sat_alt_km", "epoch", "ap_nt"}

    if not required.issubset(df.columns) or f107_calendar is None:

        return pd.Series(density, index=df.index)

    lat = df["sat_lat_deg"].to_numpy(dtype=float)
    lon = df["sat_lon_deg"].to_numpy(dtype=float)
    alt = df["sat_alt_km"].to_numpy(dtype=float)
    epoch = df["epoch"]
    ap = pd.to_numeric(df["ap_nt"], errors="coerce").to_numpy(dtype=float)

    dates_for_lookup = epoch.dt.floor("D").dt.tz_localize(None)

    f107a_lookup = dates_for_lookup.map(f107_calendar["f107_81day_avg"])
    f107prev_lookup = dates_for_lookup.map(f107_calendar["f107_prev_day"])

    f107a = f107a_lookup.to_numpy(dtype=float)
    f107prev = f107prev_lookup.to_numpy(dtype=float)

    valid = (
        np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
        & np.isfinite(f107a) & np.isfinite(f107prev)
        & (alt > 0) & (alt < 2000)  # MSIS not valid well beyond this
    )

    if valid.sum() == 0:

        return pd.Series(density, index=df.index)

    ap_valid = ap[valid]

    ap_valid = np.where(np.isfinite(ap_valid), ap_valid, 10.0)  # mild default

    aps_array = np.tile(ap_valid.reshape(-1, 1), (1, 7))

    dates_valid = (
        epoch.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()[valid]
    )

    try:

        result = pymsis.calculate(
            dates=dates_valid,
            lons=lon[valid],
            lats=lat[valid],
            alts=alt[valid],
            f107s=f107prev[valid],
            f107as=f107a[valid],
            aps=aps_array,
            geomagnetic_activity=1,
            version=2.1,
        )

        density[valid] = result[:, pymsis.Variable.MASS_DENSITY]

    except Exception as exc:

        print(f"  WARNING: pymsis batch call failed ({exc}); leaving NaN.")

    return pd.Series(density, index=df.index)


def king_hele_decay_rate(semi_major_axis_km, density_kg_m3, area_to_mass_m2_kg):
    """
    Simplified King-Hele secular decay rate for near-circular orbits.
    Returns approximate semi-major-axis decay in km/day.

    da/rev (m) = -2*pi*Cd*(A/m)*rho*a_m^2
    converted to per-day using orbital period.

    This is a first-order analytical estimate, not a substitute
    for numerical propagation - it's meant to hand the ML model a
    real physics-informed starting point rather than raw elements
    alone.
    """

    a_km = np.asarray(semi_major_axis_km, dtype=float)
    rho = np.asarray(density_kg_m3, dtype=float)
    am = np.asarray(area_to_mass_m2_kg, dtype=float)

    valid = (
        np.isfinite(a_km) & np.isfinite(rho) & np.isfinite(am)
        & (a_km > 0) & (rho >= 0) & (am > 0)
    )

    rate = np.full(len(a_km), np.nan)

    if valid.sum() == 0:
        return rate

    a_m = a_km[valid] * 1000.0

    n_rad_s = np.sqrt(MU_EARTH / a_km[valid] ** 3)  # rad/s
    period_s = 2 * np.pi / n_rad_s

    delta_a_per_rev_m = (
        -2 * np.pi * CD_DRAG_COEFFICIENT * am[valid] * rho[valid] * a_m ** 2
    )

    delta_a_per_day_km = (
        (delta_a_per_rev_m / 1000.0) * (86400.0 / period_s)
    )

    rate[valid] = delta_a_per_day_km

    return rate


# ============================================================
# PHYSICS FEATURES
# ============================================================

def create_physics_features(df, category_maps=None, f107_calendar=None):

    print("Creating physics features...")

    numeric_columns = [
        "altitude_km", "inclination", "raan", "eccentricity",
        "arg_perigee", "mean_anomaly", "mean_motion", "mean_motion_dot",
        "bstar", "mass", "width", "height", "depth", "diameter", "span",
        "xsectmax", "xsectmin", "xsectavg", "kp_x10", "sunspot_number",
        "dst_nt", "ap_nt", "f107_sfu", "days_since_launch",
        "remaining_lifetime_days",
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    if "active" in df.columns:

        # Force a stable boolean dtype on every batch, including ones
        # where this column happens to be entirely NaN. Without this,
        # PyArrow infers type "null" for all-NaN batches and type
        # "bool" for batches with real data, which breaks the Parquet
        # writer once it's already committed to a schema from an
        # earlier batch.
        df["active"] = df["active"].astype("boolean")

    for column in PHYSICAL_MEASUREMENT_COLUMNS:

        if column in df.columns:

            df[f"{column}_was_missing"] = (
                df[column].isna().astype("int8")
            )

    if category_maps:

        for column in CATEGORICAL_COLUMNS:

            if column in df.columns and column in category_maps:

                cleaned = df[column].astype(str).str.strip()

                df[f"{column}_encoded"] = (
                    cleaned.map(category_maps[column])
                    .fillna(-1)
                    .astype("int32")
                )

    df["epoch"] = pd.to_datetime(
        df["epoch"], errors="coerce", utc=True
    )

    if "launch_date" in df.columns:

        df["launch_date"] = pd.to_datetime(
            df["launch_date"], errors="coerce", utc=True
        )

    if "altitude_km" in df.columns:

        df["orbital_radius_km"] = EARTH_RADIUS_KM + df["altitude_km"]

    if "orbital_radius_km" in df.columns:

        df["orbital_velocity_km_s"] = np.sqrt(
            MU_EARTH / df["orbital_radius_km"]
        )

    if "mean_motion" in df.columns:

        n_rad_s = df["mean_motion"] * 2 * np.pi / 86400

        df["semi_major_axis_km"] = (
            MU_EARTH / (n_rad_s ** 2)
        ) ** (1 / 3)

        df["semi_major_axis_km"] = df["semi_major_axis_km"].replace(
            [np.inf, -np.inf], np.nan
        )

    if {"semi_major_axis_km", "eccentricity"}.issubset(df.columns):

        a = df["semi_major_axis_km"]
        e = df["eccentricity"]

        df["perigee_altitude_calc_km"] = a * (1 - e) - EARTH_RADIUS_KM
        df["apogee_altitude_calc_km"] = a * (1 + e) - EARTH_RADIUS_KM
        df["altitude_range_calc_km"] = (
            df["apogee_altitude_calc_km"] - df["perigee_altitude_calc_km"]
        )

    if {"mass", "xsectavg"}.issubset(df.columns):

        mass = df["mass"].replace(0, np.nan)
        area = df["xsectavg"].replace(0, np.nan)

        df["ballistic_mass_area"] = mass / area
        df["area_to_mass"] = area / mass

    if "bstar" in df.columns:

        df["bstar_abs"] = df["bstar"].abs()
        df["bstar_log"] = np.log1p(df["bstar"].abs())

    if "mean_motion_dot" in df.columns:

        df["mean_motion_dot_abs"] = df["mean_motion_dot"].abs()
        df["mean_motion_dot_log"] = np.log1p(df["mean_motion_dot"].abs())

    if "f107_sfu" in df.columns:

        df["f107_deviation"] = df["f107_sfu"] - df["f107_sfu"].median()

    if "kp_x10" in df.columns:

        df["kp"] = df["kp_x10"] / 10.0

    if "epoch" in df.columns:

        df["day_of_year"] = df["epoch"].dt.dayofyear

        month = df["epoch"].dt.month
        df["season"] = ((month - 1) // 3) + 1

        year = df["epoch"].dt.year
        day_frac = df["epoch"].dt.dayofyear / 365.25
        year_decimal = year + day_frac

        df["solar_cycle_phase"] = solar_cycle_phase(year_decimal)

    # ========================================================
    # NEW: real position + real atmospheric density + King-Hele
    # ========================================================

    print("  Propagating approximate sub-satellite position...")

    lat, lon, alt = compute_geodetic_position(df)

    df["sat_lat_deg"] = lat
    df["sat_lon_deg"] = lon
    df["sat_alt_km"] = alt

    print("  Calling pymsis for atmospheric density...")

    df["msis_density_kg_m3"] = compute_msis_density(df, f107_calendar)

    df["msis_density_log"] = np.log1p(
        df["msis_density_kg_m3"] * 1e12  # rescale so log is well-behaved
    )

    if "area_to_mass" in df.columns:

        print("  Computing King-Hele physics decay-rate estimate...")

        df["king_hele_decay_rate_km_day"] = king_hele_decay_rate(
            df["semi_major_axis_km"],
            df["msis_density_kg_m3"],
            df["area_to_mass"]
        )

    # ========================================================
    # Old F10.7-only proxy kept as a fallback/comparison feature
    # ========================================================

    if "f107_sfu" in df.columns and "season" in df.columns:

        season_density_factor = df["season"].map({
            1: 0.9, 2: 1.0, 3: 1.15, 4: 1.0
        })

        normalized_flux = np.maximum(df["f107_sfu"] - 70, 0) / 100

        df["atm_density_proxy"] = (
            np.log1p(normalized_flux) + np.log(season_density_factor)
        )

    if "f107_sfu" in df.columns:

        df["f107_7day_rolling"] = (
            df["f107_sfu"].rolling(window=7, min_periods=1).mean()
        )

        df["f107_deviation_from_rolling"] = (
            df["f107_sfu"] - df["f107_7day_rolling"]
        )

    if "area_to_mass" in df.columns and "f107_sfu" in df.columns:

        df["drag_sensitivity_to_sw"] = df["area_to_mass"] * df["f107_sfu"]

    if "altitude_km" in df.columns and "eccentricity" in df.columns:

        df["perigee_drag_coupling"] = df["altitude_km"] * df["eccentricity"]

    if "inclination" in df.columns and "f107_sfu" in df.columns:

        cos_inclination = np.cos(np.radians(df["inclination"]))

        df["inclination_sw_coupling"] = (
            cos_inclination.abs() * df["f107_sfu"]
        )

    if {"epoch", "launch_date"}.issubset(df.columns):

        calculated_age = (
            (df["epoch"] - df["launch_date"]).dt.total_seconds() / 86400
        )

        df["age_days_calc"] = calculated_age.clip(lower=0)

    return df


# ============================================================
# HISTORICAL DECAY FEATURES (unchanged from v4)
# ============================================================

def create_decay_history(df):

    print("Creating orbital decay history features...")

    required = {"norad_id", "epoch", "altitude_km"}

    if not required.issubset(df.columns):

        print("WARNING: Missing columns required for decay history.")

        return df

    df["norad_id"] = pd.to_numeric(df["norad_id"], errors="coerce")

    df["epoch"] = pd.to_datetime(df["epoch"], errors="coerce", utc=True)

    df = df.sort_values(["norad_id", "epoch"], kind="mergesort")

    grouped = df.groupby("norad_id", sort=False)

    df["tle_dt_days"] = (
        grouped["epoch"].diff().dt.total_seconds() / 86400
    )

    dt = df["tle_dt_days"].where(df["tle_dt_days"] > 0)

    previous_altitude = grouped["altitude_km"].shift(1)

    df["altitude_change"] = df["altitude_km"] - previous_altitude

    df["altitude_decay_rate_km_day"] = df["altitude_change"] / dt

    df["decay_rate_7day_avg"] = (
        grouped["altitude_decay_rate_km_day"]
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )

    df["decay_rate_30day_avg"] = (
        grouped["altitude_decay_rate_km_day"]
        .transform(lambda x: x.rolling(30, min_periods=1).mean())
    )

    df["decay_rate_90day_avg"] = (
        grouped["altitude_decay_rate_km_day"]
        .transform(lambda x: x.rolling(90, min_periods=1).mean())
    )

    df["decay_acceleration_30day"] = (
        grouped["decay_rate_30day_avg"].diff()
    )

    df["decay_trend"] = (
        (df["decay_acceleration_30day"] > 0).astype(int)
        - (df["decay_acceleration_30day"] < 0).astype(int)
    )

    if "mean_motion" in df.columns:

        previous_mm = grouped["mean_motion"].shift(1)

        df["mean_motion_change"] = df["mean_motion"] - previous_mm

        df["mean_motion_change_rate"] = df["mean_motion_change"] / dt

    if "bstar" in df.columns:

        previous_bstar = grouped["bstar"].shift(1)

        df["bstar_change"] = df["bstar"] - previous_bstar

    if "mean_motion_dot" in df.columns:

        previous_mmdot = grouped["mean_motion_dot"].shift(1)

        df["mean_motion_dot_change"] = df["mean_motion_dot"] - previous_mmdot

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print(f"Reading:\n{INPUT}\n")

    if not INPUT.exists():

        raise FileNotFoundError(f"Master dataset not found:\n{INPUT}")

    category_maps = discover_category_maps(INPUT, CATEGORICAL_COLUMNS)

    f107_calendar = build_f107_calendar(INPUT)

    parquet = pq.ParquetFile(INPUT)

    writer = None
    target_schema = None
    total = 0

    for batch in parquet.iter_batches(batch_size=BATCH_SIZE):

        print(f"\nProcessing batch starting at {total:,}...")

        df = batch.to_pandas()

        df = create_physics_features(
            df,
            category_maps=category_maps,
            f107_calendar=f107_calendar
        )

        df = create_decay_history(df)

        df = df.replace([np.inf, -np.inf], np.nan)

        table = pa.Table.from_pandas(df, preserve_index=False)

        if writer is None:

            writer = pq.ParquetWriter(
                OUTPUT, table.schema, compression="snappy"
            )
            target_schema = table.schema

        else:
            # ========================================
            # SCHEMA NORMALIZATION (FIX)
            # ========================================
            # If schema differs, reconcile before writing.
            # NOTE: the original version of this block only caught
            # pa.lib.ArrowTypeError, but the actual exception PyArrow
            # raises for a bool-column-cast-into-a-null-typed-target
            # is pa.lib.ArrowNotImplementedError - a sibling class, not
            # a subclass - so it slipped through uncaught. Catching the
            # shared base class fixes that.
            try:
                table = table.cast(target_schema)
            except pa.lib.ArrowException as cast_error:
                print(f"  Schema mismatch detected; reconciling types...")
                print(f"  Error was: {cast_error}")
                for i in range(min(len(target_schema), len(table.schema))):
                    if target_schema[i].type != table.schema[i].type:
                        print(f"    col '{target_schema[i].name}': {target_schema[i].type} -> {table.schema[i].type}")

                # Build unified schema that accommodates both
                unified_fields = {}

                for i in range(len(target_schema)):
                    unified_fields[i] = target_schema[i]

                for i in range(len(table.schema)):
                    if i < len(target_schema):
                        target_type_str = str(target_schema[i].type)
                        new_type_str = str(table.schema[i].type)

                        # null + bool -> bool
                        if target_type_str == "null" and new_type_str == "bool":
                            unified_fields[i] = table.schema[i]
                        # null + any_type -> any_type
                        elif target_type_str == "null" and new_type_str != "null":
                            unified_fields[i] = table.schema[i]
                        # int64 + double -> double
                        elif target_type_str == "int64" and new_type_str == "double":
                            unified_fields[i] = table.schema[i]

                # Create and apply unified schema
                unified_schema = pa.schema([unified_fields[i] for i in sorted(unified_fields.keys())])
                table = table.cast(unified_schema)
                target_schema = unified_schema
                print(f"  Schema reconciled and applied.")

        writer.write_table(table)

        total += len(df)

        print(f"Written {total:,} rows")

        del df, table, batch
        gc.collect()

    if writer is not None:
        writer.close()

    print("\n================================")
    print("FEATURE ENGINEERING COMPLETE")
    print(f"Output:\n{OUTPUT}")
    print(f"Rows: {total:,}")
    print("================================")

    print("\nNEW FEATURES ADDED (this version):")
    print("  Position: sat_lat_deg, sat_lon_deg, sat_alt_km (two-body approx)")
    print("  Density: msis_density_kg_m3, msis_density_log (real NRLMSIS-2.0)")
    print("  Physics: king_hele_decay_rate_km_day")
    print("  (Categorical encodings / missing-indicators unchanged from v4)")


if __name__ == "__main__":

    main()
