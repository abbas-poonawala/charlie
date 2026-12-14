"""Production inference helpers for the stratified lifetime ensemble.

The deployed model package contains its router, per-band quantile regressors,
median imputer, feature ordering, and interval widening factors.  Live
inference intentionally supplies only features derivable from one current TLE
and SATCAT record; the packaged imputer fills the remaining features.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

_PACKAGE: Optional[Dict[str, Any]] = None
_MU_EARTH = 398600.4418  # km^3/s^2
_R_EARTH = 6378.137     # km


def load_ensemble() -> Dict[str, Any]:
    """Load the ensemble package once, lazily, and return the cached package."""
    global _PACKAGE
    if _PACKAGE is None:
        model_path = config.LIFETIME_ENSEMBLE_MODEL
        if not model_path.exists():
            raise FileNotFoundError(
                f"Ensemble model not found: {model_path}"
            )
        _PACKAGE = joblib.load(model_path)
    return _PACKAGE


def _float_or_nan(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def _safe_log_abs(value: float) -> float:
    value = _float_or_nan(value)
    if math.isnan(value):
        return float("nan")
    return math.log1p(abs(value))


def _parse_launch_date(satcat: Dict[str, Any]) -> Optional[datetime]:
    raw = str(satcat.get("LAUNCH_DATE", "")).strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_tle_exponent(field: str) -> float:
    """Parse an 8-character TLE mantissa/exponent field such as ``18000-3``."""
    text = field.strip()
    if len(text) < 3:
        return float("nan")
    try:
        exponent = int(text[-2:])
        mantissa_text = text[:-2]
        sign = -1.0 if mantissa_text.startswith("-") else 1.0
        digits = mantissa_text[1:] if mantissa_text[:1] in "+-" else mantissa_text
        return sign * float(f"0.{digits}") * (10.0 ** exponent)
    except (ValueError, OverflowError):
        return float("nan")


def _tle_elements(orbital_state: Dict[str, Any]) -> Dict[str, float]:
    """Extract the exact orbital-element/derivative fields carried by a TLE."""
    line1 = orbital_state.get("tle_line1")
    line2 = orbital_state.get("tle_line2")
    if not line1 or not line2:
        return {}

    try:
        return {
            "inclination": float(line2[8:16]),
            "raan": float(line2[17:25]),
            "eccentricity": float(f"0.{line2[26:33].strip()}"),
            "arg_perigee": float(line2[34:42]),
            "mean_anomaly": float(line2[43:51]),
            # TLE training feature is revolutions/day.
            "mean_motion": float(line2[52:63]),
            # TLE training feature is revolutions/day^2.
            "mean_motion_dot": float(line1[33:43]),
            "bstar": _parse_tle_exponent(line1[53:61]),
        }
    except (ValueError, IndexError):
        return {}


def build_ensemble_features_from_state(
    orbital_state: Dict[str, Any],
    satcat: Dict[str, Any],
) -> Dict[str, float]:
    """Map live orbital/SATCAT state to the ensemble's live-derivable features.

    Features that require a history, solar/weather feed, density model, or
    external physical dimensions are intentionally omitted so the baked-in
    training imputer can fill them with the learned medians.
    """
    feat: Dict[str, float] = {}
    tle = _tle_elements(orbital_state)

    perigee = _float_or_nan(orbital_state.get("perigee_km"))
    apogee = _float_or_nan(orbital_state.get("apogee_km"))
    period_min = _float_or_nan(orbital_state.get("period_min"))
    altitude = (
        (perigee + apogee) / 2.0
        if not (math.isnan(perigee) or math.isnan(apogee))
        else float("nan")
    )

    feat["altitude_km"] = altitude
    feat["perigee_altitude_calc_km"] = perigee
    feat["apogee_altitude_calc_km"] = apogee
    feat["altitude_range_calc_km"] = (
        apogee - perigee
        if not (math.isnan(perigee) or math.isnan(apogee))
        else float("nan")
    )

    # Prefer exact TLE elements; fall back to the orbital_state values where
    # the live tracker already has an equivalent value.
    for state_key, feature_key in (
        ("inclination_deg", "inclination"),
        ("eccentricity", "eccentricity"),
        ("raan", "raan"),
        ("arg_perigee_deg", "arg_perigee"),
        ("mean_anomaly_deg", "mean_anomaly"),
    ):
        value = _float_or_nan(tle.get(feature_key, orbital_state.get(state_key)))
        if not math.isnan(value):
            feat[feature_key] = value

    # mean_motion in the training set is rev/day, not rad/s.
    mean_motion = _float_or_nan(
        tle.get("mean_motion", (1440.0 / period_min if not math.isnan(period_min) and period_min > 0 else float("nan")))
    )
    if not math.isnan(altitude):
        # Match the training pipeline: orbital_radius is Earth radius + altitude.
        radius = _R_EARTH + altitude
        if radius > 0:
            feat["orbital_radius_km"] = radius
            feat["orbital_velocity_km_s"] = math.sqrt(_MU_EARTH / radius)

    if not math.isnan(mean_motion):
        feat["mean_motion"] = mean_motion
        n_rad_s = mean_motion * 2.0 * math.pi / 86400.0
        if n_rad_s > 0:
            feat["semi_major_axis_km"] = (_MU_EARTH / (n_rad_s ** 2)) ** (1.0 / 3.0)

    ecc = feat.get("eccentricity", _float_or_nan(tle.get("eccentricity")))
    if math.isnan(ecc) and not (math.isnan(perigee) or math.isnan(apogee)):
        radius_perigee = _R_EARTH + perigee
        radius_apogee = _R_EARTH + apogee
        denom = radius_apogee + radius_perigee
        if denom > 0:
            ecc = (radius_apogee - radius_perigee) / denom
    if not math.isnan(ecc):
        feat["eccentricity"] = ecc
        if "semi_major_axis_km" in feat:
            a = feat["semi_major_axis_km"]
            feat["perigee_altitude_calc_km"] = a * (1.0 - ecc) - _R_EARTH
            feat["apogee_altitude_calc_km"] = a * (1.0 + ecc) - _R_EARTH
            feat["altitude_range_calc_km"] = (
                feat["apogee_altitude_calc_km"] - feat["perigee_altitude_calc_km"]
            )

    bstar = _float_or_nan(tle.get("bstar", orbital_state.get("early_bstar")))
    mean_motion_dot = _float_or_nan(
        tle.get("mean_motion_dot", orbital_state.get("early_mean_motion_dot"))
    )
    if not math.isnan(bstar):
        feat["bstar"] = bstar
        feat["bstar_abs"] = abs(bstar)
        feat["bstar_log"] = _safe_log_abs(bstar)
    if not math.isnan(mean_motion_dot):
        feat["mean_motion_dot"] = mean_motion_dot
        feat["mean_motion_dot_abs"] = abs(mean_motion_dot)
        feat["mean_motion_dot_log"] = _safe_log_abs(mean_motion_dot)

    launch_date = _parse_launch_date(satcat)
    if launch_date is not None:
        feat["days_since_launch"] = (
            datetime.now(timezone.utc) - launch_date
        ).total_seconds() / 86400.0

    return feat


def predict_lifetime_ensemble(feature_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Predict the routed lifetime band and its median / 80% interval."""
    package = load_ensemble()
    features = package["features"]
    row = pd.DataFrame([
        {feature: feature_dict.get(feature, np.nan) for feature in features}
    ])
    imputer = package["imputer"]
    row_imputed = pd.DataFrame(
        imputer.transform(row), columns=features
    )

    band = package["router"].predict(row_imputed)[0]
    models = package["band_models"][band]
    lower = max(0.0, float(np.expm1(models["lower"].predict(row_imputed)[0])))
    median = max(0.0, float(np.expm1(models["median"].predict(row_imputed)[0])))
    upper = max(0.0, float(np.expm1(models["upper"].predict(row_imputed)[0])))
    lower, upper = min(lower, upper), max(lower, upper)

    # Apply the calibrated per-band widening embedded in the model package.
    factor = float(package.get("widen_factor", {}).get(band, 1.0))
    if factor != 1.0:
        med_log = math.log1p(median)
        lo_log = math.log1p(lower)
        up_log = math.log1p(upper)
        lower = max(0.0, math.expm1(med_log - (med_log - lo_log) * factor))
        upper = max(0.0, math.expm1(med_log + (up_log - med_log) * factor))

    return {
        "predicted_band": str(band),
        "median_days": round(median, 1),
        "lower_days": round(lower, 1),
        "upper_days": round(upper, 1),
    }
