"""
config.py — Single source of truth for all file paths in the OrbitScreen
project. Every script imports from here instead of hardcoding relative
paths, so the project works no matter which folder a script is run from.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# --- Lifetime prediction component ---
LIFETIME_DATASET = DATA_DIR / "orbital_decay_dataset.csv"
LIFETIME_TEMPORAL_DATASET = DATA_DIR / "multi_snapshot_training_set.csv"
LIFETIME_MODEL = MODELS_DIR / "orbitscreen_lifetime_model.joblib"          # legacy – kept for reference
LIFETIME_BASELINE_MEDIANS = MODELS_DIR / "orbitscreen_baseline_medians.joblib"
LIFETIME_COEFFICIENTS = MODELS_DIR / "lifetime_model_coefficients.csv"
TLE_TARGET_LIST = DATA_DIR / "tle_history_target_list.csv"

# --- Stratified quantile ensemble (production lifetime model) ---
# Produced by src/lifetime/06_train_stratified_ensemble_v1.py.
# Contains: router (band classifier), band_models (quantile regressors),
# imputer, features list, widen_factor, quantiles.
LIFETIME_ENSEMBLE_MODEL = MODELS_DIR / "stratified_quantile_ensemble_v1.joblib"
LIFETIME_ENSEMBLE_METRICS = MODELS_DIR / "stratified_quantile_ensemble_v1_metrics.json"

# --- Collision risk component (Kelvins CDM data) ---
# NOTE: these files are NOT yet present in this project. They must be
# downloaded from the ESA Kelvins Collision Avoidance Challenge and
# placed here before src/collision/collision_risk_pipeline.py will run.
COLLISION_TRAIN_DATA = DATA_DIR / "train_data.csv"
COLLISION_TEST_DATA = DATA_DIR / "test_data.csv"
COLLISION_MODEL = MODELS_DIR / "collision_risk_model.pkl"

# --- Live tracking ---
# (no local files -- fetches live from KeepTrack / Space-Track)

if __name__ == "__main__":
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print()
    print("Checking expected files:")
    for name, path in [
        ("Lifetime dataset", LIFETIME_DATASET),
        ("Lifetime model", LIFETIME_MODEL),
        ("Baseline medians", LIFETIME_BASELINE_MEDIANS),
        ("Collision train data", COLLISION_TRAIN_DATA),
        ("Collision test data", COLLISION_TEST_DATA),
    ]:
        status = "FOUND" if path.exists() else "MISSING"
        print(f"  [{status}] {name}: {path}")
