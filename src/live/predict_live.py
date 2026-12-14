"""
predict_live.py — OrbitScreen live lifetime prediction bridge.

The public prediction signature is kept stable for orbital_path_simulator.py,
but the legacy model argument is ignored. The production stratified quantile
ensemble is loaded lazily by src.lifetime.predict_ensemble.

Run this on a machine with normal internet access (see live_tracking.py
notes on the sandbox restriction).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

from datetime import datetime, timezone

try:
    from src.live.live_tracking import get_live_orbital_state, fetch_satcat_metadata
except ImportError:
    # Fallback for running this file directly from within src/live/
    from live_tracking import get_live_orbital_state, fetch_satcat_metadata


# The ensemble module owns lazy model loading. Legacy config paths remain for
# backward compatibility elsewhere in the app.
from src.lifetime.predict_ensemble import (
    build_ensemble_features_from_state,
    predict_lifetime_ensemble,
)

ACTIVE_STATUS_CODES = {"+", "P", "B", "S", "X"}


def classify_tier(days: float) -> str:
    years = days / 365.25
    if years < 1:
        return "SHORT-TERM"
    if years < 5:
        return "MEDIUM-TERM"
    if years < 10:
        return "LONG-TERM"
    return "VERY LONG-TERM"


def is_actively_maintained(satcat: dict) -> bool:
    """Return True for (KeepTrack-derived) SATCAT-style operational status codes for active objects."""
    return satcat.get("OPS_STATUS_CODE", "").strip() in ACTIVE_STATUS_CODES


def _launch_date(satcat: dict):
    raw = str(satcat.get("LAUNCH_DATE", "")).strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def predict_lifetime_from_state(model, orbital_state: dict, satcat: dict, norad_id: int) -> dict:
    """Predict lifetime from an already-fetched live state.

    ``model`` is intentionally ignored for API compatibility with
    ``orbital_path_simulator.py``; the ensemble is loaded lazily by
    ``src.lifetime.predict_ensemble``.
    """
    object_name = orbital_state.get("object_name", "UNKNOWN")
    object_type = satcat.get("OBJECT_TYPE", "UNK").strip() if satcat else "UNK"
    ops_status = satcat.get("OPS_STATUS_CODE", "").strip() if satcat else ""

    # Do not hard-block active/maintained objects. The ensemble can still be
    # exercised against a live TLE (useful for diagnostics and UI testing),
    # but its training target represents natural orbital decay, so active
    # spacecraft are explicitly marked out-of-domain in the result.
    out_of_domain = bool(satcat and is_actively_maintained(satcat))
    domain_warning = (
        "This object is active/maintained and is outside the lifetime model's "
        "natural-decay training domain. The prediction is diagnostic only; "
        "use production lifetime output primarily for debris, defunct payloads, "
        "and spent rocket bodies."
        if out_of_domain else None
    )

    feature_dict = build_ensemble_features_from_state(orbital_state, satcat or {})
    prediction = predict_lifetime_ensemble(feature_dict)

    launch_date = _launch_date(satcat or {})
    elapsed_days = None
    total_lifetime_days = None
    if launch_date is not None:
        elapsed_days = (datetime.now(timezone.utc) - launch_date).total_seconds() / 86400.0
        total_lifetime_days = prediction["median_days"] + elapsed_days

    median_days = float(prediction["median_days"])
    return {
        "object_name": object_name,
        "norad_id": norad_id,
        "object_type": object_type,
        "ops_status_code": ops_status,
        "prediction_applicable": True,
        "out_of_domain": out_of_domain,
        "model_domain_warning": domain_warning,
        "launch_date": launch_date.strftime("%Y-%m-%d") if launch_date else None,
        "elapsed_days_since_launch": elapsed_days,
        "current_perigee_km": orbital_state.get("perigee_km"),
        "current_apogee_km": orbital_state.get("apogee_km"),
        "current_position": {
            "lat": orbital_state.get("current_latitude"),
            "lon": orbital_state.get("current_longitude"),
            "alt_km": orbital_state.get("current_altitude_km"),
        } if orbital_state.get("position_reliable") else None,
        "predicted_band": prediction["predicted_band"],
        "median_days": prediction["median_days"],
        "lower_days": prediction["lower_days"],
        "upper_days": prediction["upper_days"],
        "predicted_total_lifetime_days": round(total_lifetime_days, 1) if total_lifetime_days is not None else None,
        "predicted_total_lifetime_years": round(total_lifetime_days / 365.25, 2) if total_lifetime_days is not None else None,
        "predicted_remaining_lifetime_days": round(median_days, 1),
        "predicted_remaining_lifetime_years": round(median_days / 365.25, 2),
        "residence_tier": classify_tier(total_lifetime_days if total_lifetime_days is not None else median_days),
        "overdue_flag": median_days <= 0.0,
    }


def predict_for_object(norad_id: int) -> dict:
    """Standalone entrypoint using the ensemble and live KeepTrack data."""
    orbital_state = get_live_orbital_state(norad_id)
    satcat = fetch_satcat_metadata(norad_id)
    return predict_lifetime_from_state(None, orbital_state, satcat, norad_id)


if __name__ == "__main__":
    test_id = 25544
    try:
        result = predict_for_object(test_id)
        print(f"OrbitScreen prediction for {result['object_name']} (NORAD {test_id}):")
        for key, value in result.items():
            print(f"  {key}: {value}")
    except Exception as exc:
        print(f"Prediction failed (expected if running in a restricted sandbox): {exc}")
