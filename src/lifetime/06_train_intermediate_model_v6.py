"""
OrbitScreen: Physics + ML Model v6
===================================

Improvements over v5:
  1. Filter training data to ONLY observed decays before 2010 (removes active satellite noise)
  2. Build 3 stratified models (short/medium/long lifetime regimes) to fix per-bin R² issues
  3. Log-transform target (lifetime_days) to align with exponential decay physics
  4. Better evaluation: report performance per regime + ensemble accuracy

Goal: Predict remaining_lifetime_days for currently-active satellites using historical decay patterns.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.impute import SimpleImputer
import joblib
import gc


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent.parent / "data"
MASTER_FILE = BASE / "processed" / "master_dataset.parquet"
FEATURES_FILE = BASE / "processed" / "engineered_features.parquet"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD ENGINEERED FEATURES
# ============================================================

print("\n" + "=" * 70)
print("LOADING ENGINEERED FEATURES")
print("=" * 70)

# Read engineered features
features_df = pd.read_parquet(FEATURES_FILE)

print(f"Loaded {len(features_df):,} total rows")
print(f"Columns: {features_df.shape[1]}")


# ============================================================
# 2. FILTER TO PRE-2010 OBSERVED DECAYS ONLY
# ============================================================

print("\n" + "=" * 70)
print("FILTERING TO PRE-2010 OBSERVED DECAYS")
print("=" * 70)

print(f"Before filter: {len(features_df):,} rows")

# Filter 1: Only rows with decay_date (observed decays)
features_df = features_df[features_df['decay_date'].notna()].copy()
print(f"After removing nulls: {len(features_df):,} rows")

# Filter 2: Only decays before 2010 (ground truth, not speculative)
features_df = features_df[features_df['decay_date'] < pd.Timestamp('2010-01-01')].copy()
print(f"After decay_date < 2010: {len(features_df):,} rows")

# Filter 3: Only positive lifetimes
features_df = features_df[features_df['lifetime_days'] > 0].copy()
print(f"After lifetime_days > 0: {len(features_df):,} rows")

print(f"\n✓ Training data locked to observed, pre-2010 decays only")


# ============================================================
# 3. DEFINE FEATURES & TARGET
# ============================================================

print("\n" + "=" * 70)
print("FEATURE SETUP")
print("=" * 70)

# All available features (same as before)
feature_list = [
    'altitude_km', 'orbital_radius_km', 'orbital_velocity_km_s', 'semi_major_axis_km',
    'eccentricity', 'inclination', 'raan', 'arg_perigee', 'mean_anomaly',
    'mean_motion', 'mean_motion_dot', 'mean_motion_dot_abs', 'mean_motion_dot_log',
    'perigee_altitude_calc_km', 'apogee_altitude_calc_km', 'altitude_range_calc_km',
    'bstar', 'bstar_abs', 'bstar_log',
    'mean_motion_change', 'mean_motion_change_rate', 'bstar_change', 'mean_motion_dot_change',
    'mass', 'width', 'height', 'depth', 'diameter', 'span',
    'xsectmax', 'xsectmin', 'xsectavg',
    'ballistic_mass_area', 'area_to_mass',
    'kp_x10', 'kp', 'sunspot_number', 'dst_nt', 'ap_nt', 'f107_sfu', 'f107_deviation',
    'days_since_launch', 'age_days_calc', 'tle_dt_days',
    'altitude_change', 'altitude_decay_rate_km_day',
    'day_of_year', 'season', 'solar_cycle_phase',
    'atm_density_proxy', 'f107_7day_rolling', 'f107_deviation_from_rolling',
    'decay_rate_7day_avg', 'decay_rate_30day_avg', 'decay_rate_90day_avg',
    'decay_acceleration_30day', 'decay_trend', 'drag_sensitivity_to_sw', 'perigee_drag_coupling',
    'inclination_sw_coupling',
    'objectclass_encoded', 'shape_encoded',
    'mass_was_missing', 'width_was_missing', 'height_was_missing', 'depth_was_missing',
    'diameter_was_missing', 'span_was_missing', 'xsectmax_was_missing', 'xsectmin_was_missing',
    'xsectavg_was_missing',
    'msis_density_log', 'king_hele_decay_rate_km_day'
]

# Filter to available features
available_features = [f for f in feature_list if f in features_df.columns]
print(f"✓ {len(available_features)} features available")

# Target: log-transform lifetime_days for physics alignment
features_df['log_lifetime_days'] = np.log1p(features_df['lifetime_days'])

target_col = 'log_lifetime_days'
X = features_df[available_features].copy()
y = features_df[target_col].copy()
norad_ids = features_df['norad_id'].copy()

# Define lifetime bins (on ORIGINAL lifetime_days, not log)
features_df['lifetime_bin'] = pd.cut(
    features_df['lifetime_days'],
    bins=[0, 365, 1825, 3650, np.inf],
    labels=['short', 'medium', 'long', 'verylong']
)

lifetime_bins = features_df['lifetime_bin'].copy()

print(f"Target: log(1 + lifetime_days)")
print(f"Features: {X.shape[1]} features, {X.shape[0]} rows")


# ============================================================
# 4. SPLIT DATA (GLOBAL STRATIFICATION)
# ============================================================

print("\n" + "=" * 70)
print("PASS 1: GLOBAL SAMPLING PLAN")
print("=" * 70)

# Stratify by lifetime bin
n_total = len(X)
n_train = int(n_total * 0.8)
n_test = n_total - n_train

# Stratified sampling
train_indices = []
test_indices = []

for bin_label in ['short', 'medium', 'long', 'verylong']:
    bin_mask = lifetime_bins == bin_label
    bin_indices = np.where(bin_mask)[0]
    
    n_bin_train = int(len(bin_indices) * 0.8)
    np.random.seed(42)
    np.random.shuffle(bin_indices)
    
    train_indices.extend(bin_indices[:n_bin_train])
    test_indices.extend(bin_indices[n_bin_train:])

train_indices = np.array(train_indices)
test_indices = np.array(test_indices)

X_train = X.iloc[train_indices].copy()
y_train = y.iloc[train_indices].copy()
norad_train = norad_ids.iloc[train_indices].copy()
lifetime_train = features_df['lifetime_days'].iloc[train_indices].copy()
bin_train = lifetime_bins.iloc[train_indices].copy()

X_test = X.iloc[test_indices].copy()
y_test = y.iloc[test_indices].copy()
norad_test = norad_ids.iloc[test_indices].copy()
lifetime_test = features_df['lifetime_days'].iloc[test_indices].copy()
bin_test = lifetime_bins.iloc[test_indices].copy()

print(f"Training rows: {len(X_train):,}")
print(f"Testing rows:  {len(X_test):,}")


# ============================================================
# 5. IMPUTATION
# ============================================================

print("\nApplying median imputation...")

imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

X_train = pd.DataFrame(X_train_imputed, columns=available_features)
X_test = pd.DataFrame(X_test_imputed, columns=available_features)


# ============================================================
# 6. HYPERPARAMETER TUNING (single best model)
# ============================================================

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING (on stratified data)")
print("=" * 70)

param_grid = {
    'learning_rate': [0.01, 0.03, 0.05],
    'max_depth': [7, 10, 15],
    'max_leaf_nodes': [31, 63, 127],
    'min_samples_leaf': [10, 20, 40],
    'l2_regularization': [0.0, 1.0, 10.0],
    'early_stopping': [True],
    'max_iter': [200, 300, 500],
    'n_iter_no_change': [20, 40, 60],
    'validation_fraction': [0.1, 0.2]
}

param_list = list(ParameterGrid(param_grid))
print(f"Searching {len(param_list)} hyperparameter combinations...")
print(f"Using GroupKFold (3 folds) with norad_id grouping to prevent same-satellite leakage")

gkf = GroupKFold(n_splits=3)
best_cv_score = -np.inf
best_params = None
best_model = None

for i, params in enumerate(param_list, 1):
    cv_scores = []
    
    for train_idx, val_idx in gkf.split(X_train, y_train, norad_train):
        X_cv_train = X_train.iloc[train_idx]
        y_cv_train = y_train.iloc[train_idx]
        X_cv_val = X_train.iloc[val_idx]
        y_cv_val = y_train.iloc[val_idx]
        
        model = HistGradientBoostingRegressor(
            random_state=42,
            **params
        )
        
        model.fit(X_cv_train, y_cv_train)
        cv_score = model.score(X_cv_val, y_cv_val)
        cv_scores.append(cv_score)
    
    mean_cv_score = np.mean(cv_scores)
    
    if mean_cv_score > best_cv_score:
        best_cv_score = mean_cv_score
        best_params = params.copy()
        print(f"  [{i}/{len(param_list)}] New best CV R²: {mean_cv_score:.4f}")

print(f"\nBest R² (CV): {best_cv_score:.4f}")
print(f"Best hyperparameters:\n{json.dumps(best_params, indent=2)}")


# ============================================================
# 7. BUILD 3 STRATIFIED MODELS
# ============================================================

print("\n" + "=" * 70)
print("BUILDING 3-MODEL STRATIFIED ENSEMBLE")
print("=" * 70)

models = {}
model_info = {}

for regime, bin_label in enumerate(['short', 'medium', 'long'], 1):
    print(f"\nModel {regime}: {bin_label.upper()} lifetime")
    
    # Get data for this regime
    train_mask = bin_train == bin_label
    test_mask = bin_test == bin_label
    
    X_regime_train = X_train[train_mask]
    y_regime_train = y_train[train_mask]
    norad_regime_train = norad_train[train_mask]
    
    X_regime_test = X_test[test_mask]
    y_regime_test = y_test[test_mask]
    norad_regime_test = norad_test[test_mask]
    lifetime_regime_test = lifetime_test[test_mask]
    
    print(f"  Training samples: {len(X_regime_train):,}")
    print(f"  Testing samples:  {len(X_regime_test):,}")
    
    # Train model for this regime
    model = HistGradientBoostingRegressor(
        random_state=42,
        **best_params
    )
    
    model.fit(X_regime_train, y_regime_train)
    
    # Evaluate
    y_regime_pred = model.predict(X_regime_test)
    
    # Convert back from log scale
    y_regime_pred_original = np.expm1(y_regime_pred)
    y_regime_test_original = np.expm1(y_regime_test)
    
    mae = np.mean(np.abs(y_regime_pred_original - y_regime_test_original))
    rmse = np.sqrt(np.mean((y_regime_pred_original - y_regime_test_original) ** 2))
    r2 = model.score(X_regime_test, y_regime_test)
    median_ae = np.median(np.abs(y_regime_pred_original - y_regime_test_original))
    
    within_20pct = np.mean(
        np.abs((y_regime_pred_original - y_regime_test_original) / y_regime_test_original) < 0.2
    ) * 100
    
    print(f"  MAE:  {mae:.2f} days")
    print(f"  RMSE: {rmse:.2f} days")
    print(f"  R²:   {r2:.4f}")
    print(f"  Median AE: {median_ae:.2f} days")
    print(f"  Within ±20%: {within_20pct:.1f}%")
    
    models[bin_label] = model
    model_info[bin_label] = {
        'n_train': len(X_regime_train),
        'n_test': len(X_regime_test),
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'median_ae': float(median_ae),
        'within_20pct': float(within_20pct)
    }


# ============================================================
# 8. BUILD VERYLONG MODEL (single, since few samples)
# ============================================================

print(f"\nModel 4: VERYLONG lifetime")

train_mask = bin_train == 'verylong'
test_mask = bin_test == 'verylong'

X_verylong_train = X_train[train_mask]
y_verylong_train = y_train[train_mask]
X_verylong_test = X_test[test_mask]
y_verylong_test = y_test[test_mask]
lifetime_verylong_test = lifetime_test[test_mask]

print(f"  Training samples: {len(X_verylong_train):,}")
print(f"  Testing samples:  {len(X_verylong_test):,}")

model_verylong = HistGradientBoostingRegressor(
    random_state=42,
    **best_params
)

model_verylong.fit(X_verylong_train, y_verylong_train)

y_verylong_pred = model_verylong.predict(X_verylong_test)
y_verylong_pred_original = np.expm1(y_verylong_pred)
y_verylong_test_original = np.expm1(y_verylong_test)

mae_verylong = np.mean(np.abs(y_verylong_pred_original - y_verylong_test_original))
rmse_verylong = np.sqrt(np.mean((y_verylong_pred_original - y_verylong_test_original) ** 2))
r2_verylong = model_verylong.score(X_verylong_test, y_verylong_test)
median_ae_verylong = np.median(np.abs(y_verylong_pred_original - y_verylong_test_original))

within_20pct_verylong = np.mean(
    np.abs((y_verylong_pred_original - y_verylong_test_original) / y_verylong_test_original) < 0.2
) * 100

print(f"  MAE:  {mae_verylong:.2f} days")
print(f"  RMSE: {rmse_verylong:.2f} days")
print(f"  R²:   {r2_verylong:.4f}")
print(f"  Median AE: {median_ae_verylong:.2f} days")
print(f"  Within ±20%: {within_20pct_verylong:.1f}%")

models['verylong'] = model_verylong
model_info['verylong'] = {
    'n_train': len(X_verylong_train),
    'n_test': len(X_verylong_test),
    'mae': float(mae_verylong),
    'rmse': float(rmse_verylong),
    'r2': float(r2_verylong),
    'median_ae': float(median_ae_verylong),
    'within_20pct': float(within_20pct_verylong)
}


# ============================================================
# 9. OVERALL ENSEMBLE EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("OVERALL ENSEMBLE PERFORMANCE")
print("=" * 70)

all_predictions = []
all_actuals = []

# Predictions for short
short_mask = bin_test == 'short'
if short_mask.sum() > 0:
    all_predictions.append(np.expm1(models['short'].predict(X_test[short_mask])))
    all_actuals.append(np.expm1(y_test[short_mask].values))

# Predictions for medium
medium_mask = bin_test == 'medium'
if medium_mask.sum() > 0:
    all_predictions.append(np.expm1(models['medium'].predict(X_test[medium_mask])))
    all_actuals.append(np.expm1(y_test[medium_mask].values))

# Predictions for long
long_mask = bin_test == 'long'
if long_mask.sum() > 0:
    all_predictions.append(np.expm1(models['long'].predict(X_test[long_mask])))
    all_actuals.append(np.expm1(y_test[long_mask].values))

# Predictions for verylong
verylong_mask = bin_test == 'verylong'
if verylong_mask.sum() > 0:
    all_predictions.append(np.expm1(models['verylong'].predict(X_test[verylong_mask])))
    all_actuals.append(np.expm1(y_test[verylong_mask].values))

all_predictions = np.concatenate(all_predictions)
all_actuals = np.concatenate(all_actuals)

ensemble_mae = np.mean(np.abs(all_predictions - all_actuals))
ensemble_rmse = np.sqrt(np.mean((all_predictions - all_actuals) ** 2))
ensemble_r2 = 1 - (np.sum((all_predictions - all_actuals) ** 2) / np.sum((all_actuals - all_actuals.mean()) ** 2))
ensemble_median_ae = np.median(np.abs(all_predictions - all_actuals))

ensemble_within_20pct = np.mean(
    np.abs((all_predictions - all_actuals) / all_actuals) < 0.2
) * 100

print(f"\nEnsemble MAE:  {ensemble_mae:.2f} days")
print(f"Ensemble RMSE: {ensemble_rmse:.2f} days")
print(f"Ensemble R²:   {ensemble_r2:.4f}")
print(f"Ensemble Median AE: {ensemble_median_ae:.2f} days")
print(f"Ensemble Within ±20%: {ensemble_within_20pct:.1f}%")


# ============================================================
# 10. SAVE MODELS & METRICS
# ============================================================

print("\n" + "=" * 70)
print("SAVING MODELS")
print("=" * 70)

# Save individual models
model_file_short = MODELS_DIR / "model_short_v6.joblib"
model_file_medium = MODELS_DIR / "model_medium_v6.joblib"
model_file_long = MODELS_DIR / "model_long_v6.joblib"
model_file_verylong = MODELS_DIR / "model_verylong_v6.joblib"

joblib.dump(models['short'], model_file_short)
joblib.dump(models['medium'], model_file_medium)
joblib.dump(models['long'], model_file_long)
joblib.dump(models['verylong'], model_file_verylong)

print(f"✓ Saved: {model_file_short.name}")
print(f"✓ Saved: {model_file_medium.name}")
print(f"✓ Saved: {model_file_long.name}")
print(f"✓ Saved: {model_file_verylong.name}")

# Save imputer
imputer_file = MODELS_DIR / "imputer_v6.joblib"
joblib.dump(imputer, imputer_file)
print(f"✓ Saved: {imputer_file.name}")

# Save metrics
metrics = {
    'data_filtering': {
        'description': 'Training data: observed decays only, before 2010-01-01',
        'n_training_rows': len(X_train),
        'n_test_rows': len(X_test)
    },
    'training_approach': 'log-transform target (lifetime_days) + 3-model stratified ensemble',
    'hyperparameters': best_params,
    'per_regime': model_info,
    'ensemble': {
        'mae': float(ensemble_mae),
        'rmse': float(ensemble_rmse),
        'r2': float(ensemble_r2),
        'median_ae': float(ensemble_median_ae),
        'within_20pct': float(ensemble_within_20pct)
    },
    'features_used': available_features
}

metrics_file = MODELS_DIR / "metrics_v6.json"
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"✓ Saved: {metrics_file.name}")

print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)
print(f"Models are ready for deployment on currently-active satellites!")
print(f"Use models/model_*_v6.joblib for predictions.")
