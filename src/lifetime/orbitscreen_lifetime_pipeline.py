"""
predict_ensemble.py — Live inference with the stratified quantile ensemble.

The model package (stratified_quantile_ensemble_v1.joblib) contains:
    router        HistGradientBoostingClassifier — predicts lifetime band
                  (short / medium / long / verylong)
    band_models   dict[band -> {lower, median, upper}] quantile regressors
    imputer       SimpleImputer (fit on training data) — fills any NaN
                  features that cannot be derived from a single live TLE
    features      ordered list of the 73 feature names the model expects
    widen_factor  dict[band -> float] — per-band log-space interval widening
                  to correct coverage from raw calibration results
    quantiles     {lower: 0.10, median: 0.50, upper: 0.90}

At live inference time most of the 73 features are NaN (solar-weather
indices, MSIS density, historical decay rates, physical dimensions from
DISCOS) and are median-imputed.  This is the documented, intentional
deployment design established in 08_predict_decay.py.

Public API
----------
load_ensemble()
    Load (or return the cached) model package.

build_ensemble_features_from_state(orbital_state, satcat, launch_date)
    Map a live orbital-state dict + SATCAT metadata into the feature dict
    the ensemble expects.  Fields that cannot be derived from a single TLE
    are left absent; the imputer handles them.

predict_lifetime_ensemble(feature_dict)
    Full inference: impute → route → quantile-predict → widen intervals.
    Returns {predicted_band, median_days, lower_days, upper_days}.
"""

import sys
import math
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy singleton — loaded once on first call, reused thereafter
# ---------------------------------------------------------------------------
_PACKAGE: Optional[Dict] = None


def load_ensemble() -> Dict:
    """Load the model package from disk once; return the cached copy thereafter."""
    global _PACKAGE
    if _PACKAGE is None:
        if not config.LIFETIME_ENSEMBLE_MODEL.exists():
            raise FileNotFoundError(
                f"Ensemble model not found: {config.LIFETIME_ENSEMBLE_MODEL}\n"
                "Run src/lifetime/06_train_stratified_ensemble_v1.py to produce it."
            )
        logger.info(f"Loading ensemble model from {config.LIFETIME_ENSEMBLE_MODEL} …")
        _PACKAGE = joblib.load(config.LIFETIME_ENSEMBLE_MODEL)
        logger.info(
            f"Ensemble loaded — {len(_PACKAGE['features'])} features, "
            f"{len(_PACKAGE['band_models'])} bands"
        )
    return _PACKAGE


# ---------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------

# Subset of the 73 training features that can be derived directly from one
# live TLE + SATCAT record.  Everything not listed here is left absent and
# filled by the baked-in imputer.
_TLE_DERIVABLE = {
    "altitude_km",
    "orbital_radius_km",
    "orbital_velocity_km_s",
    "semi_major_axis_km",
    "eccentricity",
    "inclination",
    "raan",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "mean_motion_dot",
    "mean_motion_dot_abs",
    "mean_motion_dot_log",
    "perigee_altitude_calc_km",
    "apogee_altitude_calc_km",
    "altitude_range_calc_km",
    "bstar",
    "bstar_abs",
    "bstar_log",
    "days_since_launch",
}

_MU_EARTH = 398600.4418   # km³/s²
_R_EARTH = 6378.137       # km


def _safe_log(x: float, fallback: float = 0.0) -> float:
    try:
        return math.log(abs(x)) if x != 0 else fallback
    except (ValueError, TypeError):
        return fallback


def build_ensemble_features_from_state(
    orbital_state: dict,
    satcat: dict,
    launch_date: Optional[datetime] = None,
) -> Dict[str, float]:
    """
    Build a feature dict from a live orbital_state + SATCAT record.

    Parameters
    ----------
    orbital_state : dict
        As returned by src.live.live_tracking.derive_orbital_params().
        Expected keys: perigee_km, apogee_km, inclination_deg, period_min,
        eccentricity (optional), bstar (optional), mean_motion_dot (optional).
    satcat : dict
        KeepTrack SATCAT-style record.  Used only for LAUNCH_DATE here.
    launch_date : datetime, optional
        Pre-parsed launch date (UTC-aware).  Avoids re-parsing if caller
        already has it.

    Returns
    -------
    dict
        Feature name → value for every feature derivable from one TLE.
        Missing features are intentionally absent; the imputer fills them.
    """
    feat: Dict[str, float] = {}

    # --- Orbital geometry ---
    perigee = orbital_state.get("perigee_km", float("nan"))
    apogee = orbital_state.get("apogee_km", float("nan"))
    inclination = orbital_state.get("inclination_deg", float("nan"))
    period_min = orbital_state.get("period_min", float("nan"))

    alt_km = (perigee + apogee) / 2.0 if not (math.isnan(perigee) or math.isnan(apogee)) else float("nan")
    feat["altitude_km"] = alt_km
    feat["perigee_altitude_calc_km"] = perigee
    feat["apogee_altitude_calc_km"] = apogee
    feat["altitude_range_calc_km"] = (apogee - perigee) if not (math.isnan(apogee) or math.isnan(perigee)) else float("nan")
    feat["inclination"] = inclination

    # Semi-major axis from period (Kepler's 3rd law)
    if not math.isnan(period_min):
        T_s = period_min * 60.0
        a = (_MU_EARTH * (T_s / (2 * math.pi)) ** 2) ** (1 / 3)
        feat["semi_major_axis_km"] = a
        feat["orbital_radius_km"] = a
        feat["orbital_velocity_km_s"] = math.sqrt(_MU_EARTH / a)
        feat["mean_motion"] = 2 * math.pi / T_s   # rad/s
    else:
        feat["semi_major_axis_km"] = float("nan")
        feat["orbital_radius_km"] = float("nan")
        feat["orbital_velocity_km_s"] = float("nan")
        feat["mean_motion"] = float("nan")

    # Eccentricity (TLE-derived when available, else estimate from perigee/apogee)
    ecc = orbital_state.get("eccentricity")
    if ecc is None or math.isnan(float(ecc)):
        if not (math.isnan(perigee) or math.isnan(apogee)):
            ecc = (apogee - perigee) / (apogee + perigee + 2 * _R_EARTH)
        else:
            ecc = float("nan")
    feat["eccentricity"] = float(ecc)

    # TLE drag terms
    bstar = orbital_state.get("bstar", 0.0) or 0.0
    mean_motion_dot = orbital_state.get("mean_motion_dot", 0.0) or 0.0

    feat["bstar"] = float(bstar)
    feat["bstar_abs"] = abs(float(bstar))
    feat["bstar_log"] = _safe_log(bstar)
    feat["mean_motion_dot"] = float(mean_motion_dot)
    feat["mean_motion_dot_abs"] = abs(float(mean_motion_dot))
    feat["mean_motion_dot_log"] = _safe_log(mean_motion_dot)

    # RAAN / arg_perigee / mean_anomaly — rarely in orbital_state dict, but include if present
    for key, feat_key in [
        ("raan", "raan"),
        ("arg_of_perigee_deg", "arg_perigee"),
        ("mean_anomaly_deg", "mean_anomaly"),
    ]:
        val = orbital_state.get(key)
        if val is not None:
            feat[feat_key] = float(val)

    # --- Temporal ---
    if launch_date is None:
        launch_date_str = satcat.get("LAUNCH_DATE", "").strip()
        if launch_date_str:
            try:
                launch_date = datetime.strptime(launch_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except ValueError:
                launch_date = None

    if launch_date is not None:
        now = datetime.now(timezone.utc)
        feat["days_since_launch"] = (now - launch_date).total_seconds() / 86400.0
    # else: absent → imputed

    return feat


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def predict_lifetime_ensemble(feature_dict: Dict) -> Dict:
    """
    Run end-to-end inference through the stratified quantile ensemble.

    Parameters
    ----------
    feature_dict : dict
        Feature name → value.  Missing features are fine; the baked-in
        imputer fills them with training-set medians.

    Returns
    -------
    dict with keys:
        predicted_band   str  — "short" / "medium" / "long" / "verylong"
        median_days      float — point estimate (50th-percentile prediction)
        lower_days       float — lower bound of the ~80% prediction interval
        upper_days       float — upper bound of the ~80% prediction interval
    """
    pkg = load_ensemble()
    router = pkg["router"]
    band_models = pkg["band_models"]
    imputer = pkg["imputer"]
    features = pkg["features"]
    widen_factor = pkg.get("widen_factor", {})

    # Build single-row DataFrame with all expected columns (NaN for absent)
    row = pd.DataFrame([{f: feature_dict.get(f, np.nan) for f in features}])
    row_imputed = pd.DataFrame(imputer.transform(row), columns=features)

    # Router → band
    band = router.predict(row_imputed)[0]

    # Specialist quantile models for that band
    lower = float(np.expm1(band_models[band]["lower"].predict(row_imputed))[0])
    median = float(np.expm1(band_models[band]["median"].predict(row_imputed))[0])
    upper = float(np.expm1(band_models[band]["upper"].predict(row_imputed))[0])

    # Sanitize
    lower = max(lower, 0.0)
    median = max(median, 0.0)
    upper = max(upper, 0.0)
    lower, upper = min(lower, upper), max(lower, upper)

    # Apply per-band log-space conformal widening (same logic as 06_train_stratified_ensemble_v1)
    factor = widen_factor.get(band, 1.0)
    if factor != 1.0:
        med_log = math.log1p(median)
        lo_log = math.log1p(lower)
        up_log = math.log1p(upper)
        lo_log_w = med_log - (med_log - lo_log) * factor
        up_log_w = med_log + (up_log - med_log) * factor
        lower = max(math.expm1(lo_log_w), 0.0)
        upper = math.expm1(up_log_w)

    return {
        "predicted_band": band,
        "median_days": round(median, 1),
        "lower_days": round(lower, 1),
        "upper_days": round(upper, 1),
    }