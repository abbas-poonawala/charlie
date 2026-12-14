"""
OrbitScreen: Final Deployment Script
======================================

Takes a satellite's orbital features (from TLE data, already processed
through the same feature pipeline as training) and outputs a decay
prediction with an uncertainty range.

Usage:
    python 08_predict_decay.py

Or import and call predict_decay(features_dict) directly.

Known limitation (documented honestly):
    Real-world calibration is ~57% (target was 80%). This means the
    "80% confidence range" printed below actually contains the true
    answer about 57% of the time in practice, due to imperfect band
    routing. Point predictions (MAE) remain the primary reliable output.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE / "models" / "stratified_quantile_ensemble_v1.joblib"


# ============================================================
# LOAD MODEL (once, at import time)
# ============================================================

print("Loading OrbitScreen model...")
package = joblib.load(MODEL_FILE)

router = package["router"]
band_models = package["band_models"]
imputer = package["imputer"]
features = package["features"]

LIFETIME_LABELS = ['short', 'medium', 'long', 'verylong']

print(f"✓ Model loaded ({len(features)} features, 4 lifetime bands)")


# ============================================================
# CORE PREDICTION FUNCTION
# ============================================================

def predict_decay(feature_dict):
    """
    feature_dict: dict mapping feature name -> value, for ONE satellite.
    Missing features are fine (imputer fills them).

    Returns a dict with the prediction, ready to print or serve via API.
    """

    # Build a single-row DataFrame with all expected columns
    row = pd.DataFrame([{f: feature_dict.get(f, np.nan) for f in features}])

    row_imputed = pd.DataFrame(
        imputer.transform(row), columns=features
    )

    # Router picks the band
    band = router.predict(row_imputed)[0]

    # Specialist model for that band gives lower/median/upper
    lower = np.expm1(band_models[band]["lower"].predict(row_imputed))[0]
    median = np.expm1(band_models[band]["median"].predict(row_imputed))[0]
    upper = np.expm1(band_models[band]["upper"].predict(row_imputed))[0]

    lower = max(lower, 0)
    median = max(median, 0)
    upper = max(upper, 0)
    lower, upper = min(lower, upper), max(lower, upper)

    return {
        "predicted_band": band,
        "median_days": round(median, 1),
        "lower_days": round(lower, 1),
        "upper_days": round(upper, 1),
    }


# ============================================================
# FORMAT OUTPUT (human-readable)
# ============================================================

def format_prediction(satellite_name, pred):
    band = pred["predicted_band"]
    median = pred["median_days"]
    lower = pred["lower_days"]
    upper = pred["upper_days"]

    lines = []
    lines.append(f"Satellite: {satellite_name}")
    lines.append(f"Predicted band: {band}")

    if band in ("long", "verylong"):
        lines.append(f"Predicted decay: {median/365.25:.1f} years")
        lines.append(f"Estimated range: {lower/365.25:.1f}-{upper/365.25:.1f} years")
    else:
        lines.append(f"Predicted decay: {median:.0f} days")
        lines.append(f"Estimated range: {lower:.0f}-{upper:.0f} days")

    lines.append("(Note: real-world calibration ~57% - use as an estimate, not a guarantee)")

    return "\n".join(lines)


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":

    # Example: replace with real extracted TLE features
    example_features = {
        "altitude_km": 280,
        "eccentricity": 0.001,
        "inclination": 51.6,
        "bstar": 0.0002,
        "mean_motion": 15.5,
        # ... remaining features will be median-imputed if missing
    }

    result = predict_decay(example_features)
    print()
    print(format_prediction("EXAMPLE_SAT", result))
