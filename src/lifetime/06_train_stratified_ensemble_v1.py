from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
)


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

INPUT = (
    BASE / "data" / "processed" / "master_ml_features.parquet"
)

MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "stratified_quantile_ensemble_v1.joblib"
METRICS_FILE = MODEL_DIR / "stratified_quantile_ensemble_v1_metrics.json"

BATCH_SIZE = 250_000

MAX_TRAIN = 500_000
MAX_TEST = 125_000

RANDOM_STATE = 42

LIFETIME_BINS = [0, 365, 1825, 3650, np.inf]
LIFETIME_LABELS = ['short', 'medium', 'long', 'verylong']

# The three quantiles we train per band. Lower/upper give the
# prediction interval; median is the "most likely" point estimate.
QUANTILES = {
    "lower": 0.10,
    "median": 0.50,
    "upper": 0.90,
}
# 90th - 10th percentile = an 80% prediction interval.
INTERVAL_CONFIDENCE = QUANTILES["upper"] - QUANTILES["lower"]

HYPERPARAMETER_TUNING = True
N_ITER_SEARCH = 12  # per band, per quantile - kept modest since this
                     # now runs 4 bands x 3 quantiles = 12 total model fits


# ============================================================
# FEATURES (unchanged from v5)
# ============================================================

FEATURES = [
    "altitude_km", "orbital_radius_km", "orbital_velocity_km_s",
    "semi_major_axis_km", "eccentricity", "inclination", "raan",
    "arg_perigee", "mean_anomaly", "mean_motion", "mean_motion_dot",
    "mean_motion_dot_abs", "mean_motion_dot_log",
    "perigee_altitude_calc_km", "apogee_altitude_calc_km",
    "altitude_range_calc_km",
    "bstar", "bstar_abs", "bstar_log", "mean_motion_change",
    "mean_motion_change_rate", "bstar_change", "mean_motion_dot_change",
    "mass", "width", "height", "depth", "diameter", "span",
    "xsectmax", "xsectmin", "xsectavg", "ballistic_mass_area",
    "area_to_mass",
    "kp_x10", "kp", "sunspot_number", "dst_nt", "ap_nt", "f107_sfu",
    "f107_deviation",
    "days_since_launch", "age_days_calc",
    "tle_dt_days", "altitude_change", "altitude_decay_rate_km_day",
    "day_of_year", "season", "solar_cycle_phase",
    "atm_density_proxy", "f107_7day_rolling", "f107_deviation_from_rolling",
    "decay_rate_7day_avg", "decay_rate_30day_avg", "decay_rate_90day_avg",
    "decay_acceleration_30day", "decay_trend",
    "drag_sensitivity_to_sw", "perigee_drag_coupling", "inclination_sw_coupling",
    "objectclass_encoded", "shape_encoded",
    "mass_was_missing", "width_was_missing", "height_was_missing",
    "depth_was_missing", "diameter_was_missing", "span_was_missing",
    "xsectmax_was_missing", "xsectmin_was_missing", "xsectavg_was_missing",
    "msis_density_log", "king_hele_decay_rate_km_day",
]


# ============================================================
# PASS 1: global sampling plan (with diagnostics to catch any
# silent row-loss, same fix as applied to v5)
# ============================================================

def build_sampling_plan(input_path):

    print("\n" + "=" * 50)
    print("PASS 1: BUILDING GLOBAL SAMPLING PLAN")
    print("=" * 50)

    pf = pq.ParquetFile(input_path)

    plan_parts = []
    global_offset = 0

    total_read = 0
    total_after_numeric = 0
    total_after_finite_check = 0

    for batch in pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["norad_id", "remaining_lifetime_days"]
    ):

        df = batch.to_pandas()

        n = len(df)

        total_read += n

        df["global_row_id"] = np.arange(global_offset, global_offset + n)

        global_offset += n

        df["remaining_lifetime_days"] = pd.to_numeric(
            df["remaining_lifetime_days"], errors="coerce"
        )

        total_after_numeric += df["remaining_lifetime_days"].notna().sum()

        df = df[
            np.isfinite(df["remaining_lifetime_days"])
            & (df["remaining_lifetime_days"] >= 0)
        ]

        total_after_finite_check += len(df)

        if len(df) == 0:
            continue

        norad = pd.to_numeric(
            df["norad_id"], errors="coerce"
        ).fillna(-1).astype("int64")

        df["is_test"] = (norad % 5) == 0

        df["lifetime_bin"] = pd.cut(
            df["remaining_lifetime_days"],
            bins=LIFETIME_BINS,
            labels=LIFETIME_LABELS,
            include_lowest=True
        )

        plan_parts.append(df[["global_row_id", "is_test", "lifetime_bin"]])

    print(f"\n[DIAGNOSTIC] Rows read from parquet file:          {total_read:,}")
    print(f"[DIAGNOSTIC] Rows with a parseable numeric target:  {total_after_numeric:,}")
    print(f"[DIAGNOSTIC] Rows passing finite & >=0 check:       {total_after_finite_check:,}")

    if not plan_parts:

        raise RuntimeError(
            "No rows survived pass 1 filtering - check remaining_lifetime_days "
            "exists and has valid values in the input file."
        )

    plan = pd.concat(plan_parts, ignore_index=True)

    print(f"[DIAGNOSTIC] Rows in final plan:                    {len(plan):,}")
    print(f"\nTotal valid rows across whole file: {len(plan):,}")

    print("\nBin distribution across whole file (before any capping):")
    print(plan["lifetime_bin"].value_counts())

    train_plan = plan[~plan["is_test"]]
    test_plan = plan[plan["is_test"]]

    def stratified_ids(sub_plan, max_total):

        n_per_bin = min(
            len(sub_plan) // 4 if len(sub_plan) else 0,
            max_total // 4
        )

        sampled = (
            sub_plan
            .groupby("lifetime_bin", group_keys=False, observed=True)
            .apply(
                lambda x: x.sample(
                    min(len(x), n_per_bin),
                    random_state=RANDOM_STATE
                ),
                include_groups=False
            )
        )

        return set(sampled["global_row_id"].tolist())

    train_ids = stratified_ids(train_plan, MAX_TRAIN)
    test_ids = stratified_ids(test_plan, MAX_TEST)

    print(
        f"\nSelected {len(train_ids):,} train rows, "
        f"{len(test_ids):,} test rows (globally stratified)"
    )

    return train_ids, test_ids


# ============================================================
# PASS 2: stream full feature columns, keep only planned rows
# ============================================================

def load_selected_rows(input_path, features, train_ids, test_ids):

    print("\n" + "=" * 50)
    print("PASS 2: LOADING FULL FEATURES FOR SELECTED ROWS")
    print("=" * 50)

    pf = pq.ParquetFile(input_path)

    available_columns = pf.schema_arrow.names

    columns_to_read = [
        c for c in features if c in available_columns
    ] + ["remaining_lifetime_days", "norad_id"]

    train_parts = []
    test_parts = []
    global_offset = 0

    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=columns_to_read):

        n = batch.num_rows

        df = batch.to_pandas()

        df["global_row_id"] = np.arange(global_offset, global_offset + n)

        global_offset += n

        batch_train = df[df["global_row_id"].isin(train_ids)]
        batch_test = df[df["global_row_id"].isin(test_ids)]

        if len(batch_train) > 0:
            train_parts.append(batch_train)

        if len(batch_test) > 0:
            test_parts.append(batch_test)

    train = pd.concat(train_parts, ignore_index=True).drop(columns=["global_row_id"])
    test = pd.concat(test_parts, ignore_index=True).drop(columns=["global_row_id"])

    return train, test


# ============================================================
# NEW: assign lifetime bin labels (needed to route rows to the
# right specialist model, both for training and at prediction time)
# ============================================================

def assign_bins(y):

    return pd.cut(
        y, bins=LIFETIME_BINS, labels=LIFETIME_LABELS, include_lowest=True
    )


# ============================================================
# NEW: train the router - a classifier that predicts WHICH band
# a satellite falls into, using only features (not the target
# itself, obviously). This is what lets us route a brand-new,
# never-before-seen satellite to the right specialist model.
# ============================================================

def train_router(X_train, y_train_bins, groups_train):

    print("\n" + "=" * 50)
    print("TRAINING ROUTER (band classifier)")
    print("=" * 50)

    group_cv = GroupKFold(n_splits=3)

    param_dist = {
        'learning_rate': [0.03, 0.05, 0.1],
        'max_iter': [200, 400],
        'max_leaf_nodes': [31, 63, 127],
        'min_samples_leaf': [10, 20, 50],
        'max_depth': [6, 10, None],
    }

    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        param_distributions=param_dist,
        n_iter=8,
        cv=group_cv,
        scoring='accuracy',
        n_jobs=2,
        random_state=RANDOM_STATE,
        verbose=1,
    )

    search.fit(X_train, y_train_bins, groups=groups_train)

    print(f"Router best CV accuracy: {search.best_score_:.4f}")

    return search.best_estimator_


# ============================================================
# NEW: train one specialist quantile model for one band, at one
# quantile level. Same HistGradientBoostingRegressor as before,
# just with loss='quantile' instead of the default squared error.
# ============================================================

def train_quantile_model(X_band, y_band_log, groups_band, quantile, band_name, quantile_name):

    print(
        f"\n  Training {band_name} / {quantile_name} "
        f"(quantile={quantile}, n={len(X_band):,})..."
    )

    n_groups = groups_band.nunique()

    if n_groups < 3 or len(X_band) < 50:

        print(
            f"    Too few samples/groups ({len(X_band)} rows, {n_groups} "
            f"satellites) for CV search - using fixed reasonable defaults."
        )

        model = HistGradientBoostingRegressor(
            loss='quantile',
            quantile=quantile,
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=63,
            min_samples_leaf=10,
            max_depth=8,
            random_state=RANDOM_STATE,
        )

        model.fit(X_band, y_band_log)

        return model

    n_splits = min(3, n_groups)

    group_cv = GroupKFold(n_splits=n_splits)

    param_dist = {
        'learning_rate': [0.03, 0.05, 0.1],
        'max_iter': [200, 400, 600],
        'max_leaf_nodes': [31, 63, 127],
        'min_samples_leaf': [5, 10, 20],
        'max_depth': [6, 8, 10],
    }

    search = RandomizedSearchCV(
        HistGradientBoostingRegressor(
            loss='quantile', quantile=quantile, random_state=RANDOM_STATE
        ),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        cv=group_cv,
        scoring='neg_mean_absolute_error',
        n_jobs=2,
        random_state=RANDOM_STATE,
        verbose=0,
    )

    search.fit(X_band, y_band_log, groups=groups_band)

    print(f"    Best CV MAE (log-space): {-search.best_score_:.4f}")

    return search.best_estimator_


# ============================================================
# MAIN
# ============================================================

def main():

    if not INPUT.exists():

        raise FileNotFoundError(
            f"\nMissing:\n{INPUT}\n\nRun 05_engineer_physics_features_v5.py first."
        )

    parquet = pq.ParquetFile(INPUT)
    available_columns = parquet.schema_arrow.names

    features = [c for c in FEATURES if c in available_columns]

    print("\n" + "=" * 50)
    print("FEATURES AVAILABLE")
    print("=" * 50)
    for f in features:
        print(f"  \u2713 {f}")
    print(f"\nTotal features: {len(features)}")

    if "remaining_lifetime_days" not in available_columns:
        raise RuntimeError("remaining_lifetime_days is missing.")

    if len(features) < 20:
        raise RuntimeError(f"Only {len(features)} usable features found. Expected >= 20")

    train_ids, test_ids = build_sampling_plan(INPUT)
    train, test = load_selected_rows(INPUT, features, train_ids, test_ids)

    print(f"\nTraining rows: {len(train):,}")
    print(f"Testing rows:  {len(test):,}")

    X_train_full = train[features].copy()
    X_test_full = test[features].copy()

    y_train_full = train["remaining_lifetime_days"].astype(float)
    y_test_full = test["remaining_lifetime_days"].astype(float)

    groups_train_full = train["norad_id"]
    groups_test_full = test["norad_id"]

    # --------------------------------------------------------
    # NEW: carve out a CALIBRATION split from training data.
    #
    # We can't measure real interval coverage on the same data
    # the quantile models were fit on (they'd look perfectly
    # calibrated by construction, since the model saw those exact
    # points during training). We also can't use the test set for
    # calibration - that would leak, and the "real" calibration
    # number we report at the end needs to come from data the
    # calibration correction has never seen either.
    #
    # So: split TRAINING data (satellite-level, like the main
    # train/test split) into fit_train (used to fit the quantile
    # models) and calib (used only to measure and correct coverage).
    # --------------------------------------------------------

    unique_train_norad = groups_train_full.unique()

    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(unique_train_norad)

    n_calib_satellites = max(1, int(len(unique_train_norad) * 0.15))
    calib_norad_set = set(unique_train_norad[:n_calib_satellites])

    is_calib_row = groups_train_full.isin(calib_norad_set).to_numpy()

    fit_mask = ~is_calib_row
    calib_mask = is_calib_row

    print(
        f"\nCarving calibration split: {n_calib_satellites:,} satellites "
        f"({calib_mask.sum():,} rows) held out from fitting, used only "
        f"to measure and correct interval coverage."
    )
    print(
        f"Fit set: {fit_mask.sum():,} rows | "
        f"Calibration set: {calib_mask.sum():,} rows"
    )

    # --------------------------------------------------------
    # Imputation - fit ONLY on the fit-training rows (not calib,
    # not test), so calibration/test imputation is a genuine
    # transform on unseen data, not something the imputer itself
    # was fit on.
    # --------------------------------------------------------

    print("\nApplying median imputation (fit on fit-split only)...")

    imputer = SimpleImputer(strategy='median')

    X_fit_imputed = pd.DataFrame(
        imputer.fit_transform(X_train_full[fit_mask]),
        columns=X_train_full.columns,
        index=X_train_full.index[fit_mask],
    )

    X_calib_imputed = pd.DataFrame(
        imputer.transform(X_train_full[calib_mask]),
        columns=X_train_full.columns,
        index=X_train_full.index[calib_mask],
    )

    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test_full),
        columns=X_test_full.columns,
        index=X_test_full.index,
    )

    # Full train (fit + calib combined) imputed, kept for the
    # ROUTER only - the router benefits from seeing all available
    # training satellites, it's not part of the coverage-calibration
    # concern since it doesn't produce intervals.
    X_train_imputed = pd.DataFrame(
        imputer.transform(X_train_full),
        columns=X_train_full.columns,
        index=X_train_full.index,
    )

    y_fit = y_train_full[fit_mask]
    y_calib = y_train_full[calib_mask]
    groups_fit = groups_train_full[fit_mask]

    # --------------------------------------------------------
    # Assign bins (based on true target - this is what the
    # specialist models are trained per-bin on; the ROUTER is
    # what predicts this bin at inference time when the true
    # target isn't known)
    # --------------------------------------------------------

    y_train_bins = assign_bins(y_train_full)  # router uses full train
    y_fit_bins = assign_bins(y_fit)
    y_calib_bins = assign_bins(y_calib)
    y_test_bins = assign_bins(y_test_full)


    # --------------------------------------------------------
    # Train the router
    # --------------------------------------------------------

    router = train_router(X_train_imputed, y_train_bins, groups_train_full)

    router_test_pred = router.predict(X_test_imputed)
    router_accuracy = accuracy_score(y_test_bins, router_test_pred)

    print(f"\nRouter test accuracy (predicting correct band): {router_accuracy:.4f}")

    # --------------------------------------------------------
    # Train specialist quantile models, one set per band
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("TRAINING SPECIALIST QUANTILE MODELS PER BAND")
    print("=" * 50)

    band_models = {}

    for band_name in LIFETIME_LABELS:

        mask = (y_fit_bins == band_name).to_numpy()

        X_band = X_fit_imputed[mask]
        y_band = y_fit.to_numpy()[mask]
        y_band_log = np.log1p(y_band)
        groups_band = groups_fit.to_numpy()[mask]
        groups_band = pd.Series(groups_band)

        print(f"\n--- Band: {band_name} (n={len(X_band):,}) ---")

        band_models[band_name] = {}

        for quantile_name, quantile_value in QUANTILES.items():

            model = train_quantile_model(
                X_band, y_band_log, groups_band,
                quantile_value, band_name, quantile_name
            )

            band_models[band_name][quantile_name] = model

    # --------------------------------------------------------
    # PREDICTION on true held-out test set
    #
    # Two evaluation modes:
    #   (a) "oracle band" - use the TRUE band to pick the specialist
    #       model. Tells us how good the specialist models
    #       themselves are, independent of routing errors.
    #   (b) "router band" - use the ROUTER's predicted band. Tells
    #       us the real, honest end-to-end performance a user
    #       would actually see (since the true band isn't known
    #       for a satellite you're actually trying to predict).
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("GENERATING PREDICTIONS")
    print("=" * 50)

    def predict_with_bands(X, chosen_bands, widen_factor=None):

        lower = np.zeros(len(X))
        median = np.zeros(len(X))
        upper = np.zeros(len(X))

        for band_name in LIFETIME_LABELS:

            mask = (chosen_bands == band_name)

            if mask.sum() == 0:
                continue

            X_band = X[mask]

            lower[mask] = np.expm1(
                band_models[band_name]["lower"].predict(X_band)
            )
            median[mask] = np.expm1(
                band_models[band_name]["median"].predict(X_band)
            )
            upper[mask] = np.expm1(
                band_models[band_name]["upper"].predict(X_band)
            )

        lower = np.maximum(lower, 0)
        median = np.maximum(median, 0)
        upper = np.maximum(upper, 0)

        # guard against quantile crossing (rare but possible with
        # independently-trained quantile models)
        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)

        # --------------------------------------------------
        # NEW: apply per-band conformal widening, if provided.
        # We widen SYMMETRICALLY around the median in log-space
        # (matches how the model actually reasons about scale),
        # by the factor measured on the held-out calibration set.
        # --------------------------------------------------
        if widen_factor is not None:

            for band_name in LIFETIME_LABELS:

                mask = (chosen_bands == band_name)

                if mask.sum() == 0:
                    continue

                factor = widen_factor.get(band_name, 1.0)

                med = median[mask]
                lo = lower[mask]
                up = upper[mask]

                med_log = np.log1p(med)
                lo_log = np.log1p(lo)
                up_log = np.log1p(up)

                lo_log_widened = med_log - (med_log - lo_log) * factor
                up_log_widened = med_log + (up_log - med_log) * factor

                lower[mask] = np.maximum(np.expm1(lo_log_widened), 0)
                upper[mask] = np.expm1(up_log_widened)

        return lower, median, upper

    # --------------------------------------------------------
    # NEW: MEASURE calibration on the held-out CALIB split (never
    # seen by the specialist models during fitting), per band.
    # Compute how much each band's interval needs to widen (in
    # log-space) so that actual coverage matches the target 80%.
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("MEASURING & CORRECTING CALIBRATION (on held-out calib split)")
    print("=" * 50)

    calib_lower_raw, calib_median_raw, calib_upper_raw = predict_with_bands(
        X_calib_imputed, y_calib_bins.to_numpy()
    )

    widen_factor = {}

    for band_name in LIFETIME_LABELS:

        mask = (y_calib_bins == band_name).to_numpy()

        if mask.sum() < 20:

            print(
                f"  {band_name}: too few calibration rows ({mask.sum()}) "
                f"- using no correction (factor=1.0)"
            )

            widen_factor[band_name] = 1.0

            continue

        y_true_band = y_calib.to_numpy()[mask]
        lo_band = calib_lower_raw[mask]
        med_band = calib_median_raw[mask]
        up_band = calib_upper_raw[mask]

        raw_coverage = (
            (y_true_band >= lo_band) & (y_true_band <= up_band)
        ).mean()

        # Binary search for the widening factor that hits target coverage,
        # in log-space (matches the symmetric-log-widening applied above)
        y_true_log = np.log1p(y_true_band)
        med_log = np.log1p(med_band)
        lo_log = np.log1p(lo_band)
        up_log = np.log1p(up_band)

        lo_half = med_log - lo_log
        up_half = up_log - med_log

        best_factor = 1.0

        for candidate_factor in np.arange(1.0, 6.01, 0.05):

            lo_test = med_log - lo_half * candidate_factor
            up_test = med_log + up_half * candidate_factor

            coverage = (
                (y_true_log >= lo_test) & (y_true_log <= up_test)
            ).mean()

            best_factor = candidate_factor

            if coverage >= INTERVAL_CONFIDENCE:
                break

        widen_factor[band_name] = float(best_factor)

        print(
            f"  {band_name}: raw coverage {raw_coverage:.1%} -> "
            f"widening factor {best_factor:.2f}x applied"
        )

    print(f"\nWidening factors: {widen_factor}")

    oracle_lower, oracle_median, oracle_upper = predict_with_bands(
        X_test_imputed, y_test_bins.to_numpy(), widen_factor=widen_factor
    )

    router_pred_bins = pd.Series(router_test_pred, index=X_test_imputed.index)

    real_lower, real_median, real_upper = predict_with_bands(
        X_test_imputed, router_pred_bins.to_numpy(), widen_factor=widen_factor
    )

    # --------------------------------------------------------
    # METRICS: point-estimate accuracy (median prediction) +
    # calibration (does the 80% interval actually contain truth
    # 80% of the time?)
    # --------------------------------------------------------

    def evaluate(y_true, lower, median, upper, label):

        mae = mean_absolute_error(y_true, median)
        rmse = np.sqrt(mean_squared_error(y_true, median))
        r2 = r2_score(y_true, median)

        within_interval = (
            (y_true.to_numpy() >= lower) & (y_true.to_numpy() <= upper)
        ).mean()

        avg_interval_width = np.mean(upper - lower)

        print(f"\n--- {label} ---")
        print(f"  MAE (median prediction):  {mae:,.2f} days")
        print(f"  RMSE (median prediction): {rmse:,.2f} days")
        print(f"  R\u00b2 (median prediction):   {r2:.4f}")
        print(
            f"  Calibration: {within_interval:.1%} of true values fall "
            f"inside the predicted {INTERVAL_CONFIDENCE:.0%} interval "
            f"(target: {INTERVAL_CONFIDENCE:.0%})"
        )
        print(f"  Average interval width: {avg_interval_width:,.2f} days")

        return {
            "mae_days": float(mae),
            "rmse_days": float(rmse),
            "r2": float(r2),
            "calibration_actual": float(within_interval),
            "calibration_target": float(INTERVAL_CONFIDENCE),
            "avg_interval_width_days": float(avg_interval_width),
        }

    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)

    oracle_metrics = evaluate(
        y_test_full, oracle_lower, oracle_median, oracle_upper,
        "ORACLE BAND (specialist models only, true band known)"
    )

    real_metrics = evaluate(
        y_test_full, real_lower, real_median, real_upper,
        "REAL END-TO-END (router + specialist models, honest test)"
    )

    # --------------------------------------------------------
    # Per-band breakdown, using the REAL (router-based) predictions
    # since that's what a user actually experiences
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("PER-BAND BREAKDOWN (real end-to-end predictions)")
    print("=" * 50)

    bin_metrics = {}

    for band_name in LIFETIME_LABELS:

        mask = (y_test_bins == band_name).to_numpy()

        n_in_bin = int(mask.sum())

        if n_in_bin == 0:
            continue

        y_bin = y_test_full.to_numpy()[mask]
        lower_bin = real_lower[mask]
        median_bin = real_median[mask]
        upper_bin = real_upper[mask]

        bin_mae = mean_absolute_error(y_bin, median_bin)
        bin_calibration = (
            (y_bin >= lower_bin) & (y_bin <= upper_bin)
        ).mean()
        bin_avg_width = np.mean(upper_bin - lower_bin)

        print(f"\n{band_name} (n={n_in_bin:,})")
        print(f"  MAE: {bin_mae:,.2f} days")
        print(
            f"  Calibration: {bin_calibration:.1%} "
            f"(target {INTERVAL_CONFIDENCE:.0%})"
        )
        print(f"  Avg interval width: {bin_avg_width:,.2f} days")

        bin_metrics[band_name] = {
            "n": n_in_bin,
            "mae_days": float(bin_mae),
            "calibration_actual": float(bin_calibration),
            "avg_interval_width_days": float(bin_avg_width),
        }

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    package = {
        "router": router,
        "band_models": band_models,
        "imputer": imputer,
        "features": features,
        "lifetime_bins": LIFETIME_BINS,
        "lifetime_labels": LIFETIME_LABELS,
        "quantiles": QUANTILES,
        "widen_factor": widen_factor,
    }

    joblib.dump(package, MODEL_FILE)

    metrics = {
        "model": "stratified_quantile_ensemble_v1",
        "router_accuracy": float(router_accuracy),
        "oracle_band_metrics": oracle_metrics,
        "real_end_to_end_metrics": real_metrics,
        "by_lifetime_bin": bin_metrics,
        "train_rows": int(len(X_train_imputed)),
        "test_rows": int(len(X_test_imputed)),
        "calib_rows": int(calib_mask.sum()),
        "num_features": len(features),
        "features": features,
        "quantiles": QUANTILES,
        "widen_factor": widen_factor,
    }

    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n\nModel saved:\n{MODEL_FILE}")
    print(f"\nMetrics saved:\n{METRICS_FILE}")


if __name__ == "__main__":

    main()
