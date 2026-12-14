"""
OrbitScreen: Script 07b — Ensemble Router Inference
=====================================================

Problem: Router picks ONE band per satellite (79% accuracy). When wrong,
the wrong specialist model's interval is used, breaking calibration
(66% actual vs 80% target).

Fix: Instead of picking top-1 band, use the router's probabilities to
pick the TOP-2 most likely bands, and blend their quantile predictions
(weighted by probability). This hedges against router errors without
retraining anything.

Input:  stratified_quantile_ensemble_v1.joblib (existing trained model)
Output: ensemble_calibration_metrics.json (before/after comparison)
        ensemble_predict() function ready for deployment
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE / "models" / "stratified_quantile_ensemble_v1.joblib"
INPUT = BASE / "data" / "processed" / "master_ml_features.parquet"

OUTPUT_METRICS = BASE / "models" / "ensemble_calibration_metrics.json"

BATCH_SIZE = 250_000
MAX_TEST = 125_000
RANDOM_STATE = 42

LIFETIME_LABELS = ['short', 'medium', 'long', 'verylong']


# ============================================================
# LOAD MODEL PACKAGE
# ============================================================

print("=" * 60)
print("LOADING TRAINED MODEL PACKAGE")
print("=" * 60)

package = joblib.load(MODEL_FILE)

router = package["router"]
band_models = package["band_models"]
imputer = package["imputer"]
features = package["features"]
QUANTILES = package["quantiles"]

INTERVAL_CONFIDENCE = QUANTILES["upper"] - QUANTILES["lower"]

print(f"✓ Loaded router, {len(band_models)} band model sets, imputer")
print(f"✓ Features: {len(features)}")
print(f"✓ Target interval confidence: {INTERVAL_CONFIDENCE:.0%}")


# ============================================================
# LOAD TEST DATA (reuse same sampling approach as script 06)
# ============================================================

print("\n" + "=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

parquet = pq.ParquetFile(INPUT)

np.random.seed(RANDOM_STATE)

# Simple approach: read a sample of rows for test evaluation
# (In production, reuse exact test_ids saved from script 06 if available)
total_rows = parquet.metadata.num_rows
print(f"Total rows in dataset: {total_rows:,}")

sample_size = min(MAX_TEST, total_rows)
skip_prob = sample_size / total_rows

test_chunks = []
rows_collected = 0

for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=features + [
    "remaining_lifetime_days", "norad_id"
]):
    df = batch.to_pandas()

    # Random sample from this batch
    mask = np.random.random(len(df)) < skip_prob
    sampled = df[mask]

    test_chunks.append(sampled)
    rows_collected += len(sampled)

    if rows_collected >= sample_size:
        break

test = pd.concat(test_chunks, ignore_index=True)
test = test.dropna(subset=["remaining_lifetime_days"])
test = test.head(sample_size)

print(f"✓ Test set: {len(test):,} rows")

X_test = test[features].copy()
y_test = test["remaining_lifetime_days"].astype(float)

X_test_imputed = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns,
    index=X_test.index,
)


# ============================================================
# ASSIGN TRUE BINS (for oracle comparison)
# ============================================================

def assign_bins(y):
    bins = [0, 365, 1825, 3650, np.inf]
    labels = LIFETIME_LABELS
    return pd.cut(y, bins=bins, labels=labels)


y_test_bins = assign_bins(y_test)


# ============================================================
# BASELINE: SINGLE-BAND ROUTER (for comparison)
# ============================================================

print("\n" + "=" * 60)
print("BASELINE: SINGLE-BAND ROUTER PREDICTIONS")
print("=" * 60)

router_single_pred = router.predict(X_test_imputed)


def predict_single_band(X, chosen_bands):
    lower = np.zeros(len(X))
    median = np.zeros(len(X))
    upper = np.zeros(len(X))

    for band_name in LIFETIME_LABELS:
        mask = (chosen_bands == band_name)
        if mask.sum() == 0:
            continue

        X_band = X[mask]
        lower[mask] = np.expm1(band_models[band_name]["lower"].predict(X_band))
        median[mask] = np.expm1(band_models[band_name]["median"].predict(X_band))
        upper[mask] = np.expm1(band_models[band_name]["upper"].predict(X_band))

    lower = np.maximum(lower, 0)
    median = np.maximum(median, 0)
    upper = np.maximum(upper, 0)
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)

    return lower, median, upper


baseline_lower, baseline_median, baseline_upper = predict_single_band(
    X_test_imputed, pd.Series(router_single_pred, index=X_test_imputed.index)
)

baseline_calibration = (
    (y_test.to_numpy() >= baseline_lower) & (y_test.to_numpy() <= baseline_upper)
).mean()

baseline_mae = mean_absolute_error(y_test, baseline_median)
baseline_width = np.mean(baseline_upper - baseline_lower)

print(f"Baseline (single-band router):")
print(f"  Calibration: {baseline_calibration:.1%} (target {INTERVAL_CONFIDENCE:.0%})")
print(f"  MAE: {baseline_mae:,.2f} days")
print(f"  Avg interval width: {baseline_width:,.2f} days")


# ============================================================
# ENSEMBLE: TOP-2 BAND ROUTER (the fix)
# ============================================================

print("\n" + "=" * 60)
print("ENSEMBLE: TOP-2 BAND BLENDED PREDICTIONS")
print("=" * 60)

router_proba = router.predict_proba(X_test_imputed)
router_classes = router.classes_  # order of bands in proba columns

print(f"Router classes order: {list(router_classes)}")


def predict_ensemble_top2(X, proba, classes):
    """
    For each row, take the top-2 highest-probability bands,
    renormalize their weights, and blend their quantile predictions.
    """
    n = len(X)
    lower = np.zeros(n)
    median = np.zeros(n)
    upper = np.zeros(n)

    # Get top-2 band indices per row, sorted descending by probability
    top2_idx = np.argsort(-proba, axis=1)[:, :2]  # shape (n, 2)

    # Group rows by their (band1, band2) pair for efficient batch prediction
    pair_keys = [tuple(sorted(classes[idx])) for idx in top2_idx]
    pair_keys = np.array([f"{a}|{b}" for a, b in
                           [tuple(classes[idx]) for idx in top2_idx]])

    unique_pairs = np.unique(
        [tuple(classes[idx]) for idx in top2_idx], axis=0
    ) if False else None  # not used; simpler loop below for clarity

    for i in range(n):
        band1, band2 = classes[top2_idx[i]]
        p1 = proba[i, top2_idx[i][0]]
        p2 = proba[i, top2_idx[i][1]]

        total = p1 + p2
        w1 = p1 / total
        w2 = p2 / total

        x_row = X.iloc[[i]]

        l1 = np.expm1(band_models[band1]["lower"].predict(x_row))[0]
        m1 = np.expm1(band_models[band1]["median"].predict(x_row))[0]
        u1 = np.expm1(band_models[band1]["upper"].predict(x_row))[0]

        l2 = np.expm1(band_models[band2]["lower"].predict(x_row))[0]
        m2 = np.expm1(band_models[band2]["median"].predict(x_row))[0]
        u2 = np.expm1(band_models[band2]["upper"].predict(x_row))[0]

        lower[i] = w1 * l1 + w2 * l2
        median[i] = w1 * m1 + w2 * m2
        upper[i] = w1 * u1 + w2 * u2

    lower = np.maximum(lower, 0)
    median = np.maximum(median, 0)
    upper = np.maximum(upper, 0)
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)

    return lower, median, upper


print("Computing ensemble predictions (row-by-row blend)...")
print("This may take a few minutes for large test sets...")

ensemble_lower, ensemble_median, ensemble_upper = predict_ensemble_top2(
    X_test_imputed, router_proba, router_classes
)

ensemble_calibration = (
    (y_test.to_numpy() >= ensemble_lower) & (y_test.to_numpy() <= ensemble_upper)
).mean()

ensemble_mae = mean_absolute_error(y_test, ensemble_median)
ensemble_width = np.mean(ensemble_upper - ensemble_lower)

print(f"\nEnsemble (top-2 band blend):")
print(f"  Calibration: {ensemble_calibration:.1%} (target {INTERVAL_CONFIDENCE:.0%})")
print(f"  MAE: {ensemble_mae:,.2f} days")
print(f"  Avg interval width: {ensemble_width:,.2f} days")


# ============================================================
# ORACLE (for reference — upper bound of what's possible)
# ============================================================

oracle_lower, oracle_median, oracle_upper = predict_single_band(
    X_test_imputed, y_test_bins
)

oracle_calibration = (
    (y_test.to_numpy() >= oracle_lower) & (y_test.to_numpy() <= oracle_upper)
).mean()

oracle_mae = mean_absolute_error(y_test, oracle_median)
oracle_width = np.mean(oracle_upper - oracle_lower)


# ============================================================
# COMPARISON REPORT
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY: BASELINE vs ENSEMBLE vs ORACLE")
print("=" * 60)

print(f"\n{'Metric':<25} {'Baseline':>12} {'Ensemble':>12} {'Oracle':>12}")
print("-" * 65)
print(f"{'Calibration':<25} {baseline_calibration:>11.1%} {ensemble_calibration:>11.1%} {oracle_calibration:>11.1%}")
print(f"{'MAE (days)':<25} {baseline_mae:>12,.0f} {ensemble_mae:>12,.0f} {oracle_mae:>12,.0f}")
print(f"{'Avg interval width':<25} {baseline_width:>12,.0f} {ensemble_width:>12,.0f} {oracle_width:>12,.0f}")

gap_recovered = ensemble_calibration - baseline_calibration
total_gap = oracle_calibration - baseline_calibration
pct_recovered = (gap_recovered / total_gap * 100) if total_gap > 0 else 0

print(f"\nCalibration gap recovered: {gap_recovered:.1%} of {total_gap:.1%} total gap ({pct_recovered:.0f}%)")


# ============================================================
# PER-BAND BREAKDOWN (using true bins, ensemble predictions)
# ============================================================

print("\n" + "=" * 60)
print("PER-BAND BREAKDOWN (ensemble predictions)")
print("=" * 60)

bin_metrics = {}

for band_name in LIFETIME_LABELS:
    mask = (y_test_bins == band_name).to_numpy()
    n_in_bin = int(mask.sum())

    if n_in_bin == 0:
        continue

    y_bin = y_test.to_numpy()[mask]
    lower_bin = ensemble_lower[mask]
    median_bin = ensemble_median[mask]
    upper_bin = ensemble_upper[mask]

    bin_mae = mean_absolute_error(y_bin, median_bin)
    bin_calibration = ((y_bin >= lower_bin) & (y_bin <= upper_bin)).mean()
    bin_width = np.mean(upper_bin - lower_bin)

    print(f"\n{band_name} (n={n_in_bin:,})")
    print(f"  MAE: {bin_mae:,.2f} days")
    print(f"  Calibration: {bin_calibration:.1%}")
    print(f"  Avg interval width: {bin_width:,.2f} days ({bin_width/365.25:.1f} years)")

    bin_metrics[band_name] = {
        "n": n_in_bin,
        "mae_days": float(bin_mae),
        "calibration": float(bin_calibration),
        "avg_interval_width_days": float(bin_width),
        "avg_interval_width_years": float(bin_width / 365.25),
    }


# ============================================================
# SAVE METRICS
# ============================================================

metrics = {
    "method": "ensemble_top2_band_blend",
    "baseline_single_band": {
        "calibration": float(baseline_calibration),
        "mae_days": float(baseline_mae),
        "avg_interval_width_days": float(baseline_width),
    },
    "ensemble_top2": {
        "calibration": float(ensemble_calibration),
        "mae_days": float(ensemble_mae),
        "avg_interval_width_days": float(ensemble_width),
    },
    "oracle_true_band": {
        "calibration": float(oracle_calibration),
        "mae_days": float(oracle_mae),
        "avg_interval_width_days": float(oracle_width),
    },
    "calibration_gap_recovered_pct": float(pct_recovered),
    "per_band_ensemble": bin_metrics,
    "test_rows": len(test),
}

OUTPUT_METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

print(f"\n\nMetrics saved to:\n{OUTPUT_METRICS}")
print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
