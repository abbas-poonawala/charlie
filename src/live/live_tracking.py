"""
live_tracking.py — Live satellite tracking integration for OrbitScreen

Pulls a satellite's CURRENT orbital state from KeepTrack (live TLE data,
via https://api.keeptrack.space), derives the same orbital parameters
(perigee, apogee, period, inclination) used to train the
lifetime-prediction model, and prepares them as model input — so
predictions reflect an object's real, current orbit rather than a static
historical snapshot.

NOTE ON RUNNING THIS: the fetch_live_tle() function requires internet
access to api.keeptrack.space, plus a free KEEPTRACK_API_KEY environment
variable (see src/services/keeptrack_client.py). If you're running this
inside a sandboxed/restricted environment, that request may be blocked —
run this file on your own machine (or wherever the app is deployed) where
that domain isn't restricted. The propagation math itself
(derive_orbital_params) has no such restriction and has been tested
against a real ISS TLE.
"""

import sys
from pathlib import Path

import numpy as np
from skyfield.api import EarthSatellite, load

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services import keeptrack_client

MU_EARTH = 398600.4418  # km^3/s^2
EARTH_RADIUS_KM = 6378.135


def fetch_satcat_metadata(norad_id: int) -> dict:
    """
    Pull SATCAT-style metadata (launch_date, object_type, owner, etc.) for
    a NORAD ID, live from KeepTrack — separate from the TLE/OMM fetch
    below, since orbital elements and catalog metadata are conceptually
    different lookups even though KeepTrack serves both off the same
    /v4/sat/{id}/omm record. Needed to compute
    remaining_lifetime = total_lifetime - elapsed_since_launch.
    """
    return keeptrack_client.fetch_satcat_metadata(norad_id, timeout=10)


def fetch_live_tle(norad_id: int) -> tuple[str, str, str]:
    """
    Pull the current live TLE for a satellite from KeepTrack.
    Returns (object_name, tle_line1, tle_line2).
    Raises an exception if the object isn't found or the request fails.
    """
    return keeptrack_client.fetch_tle_by_norad_id(norad_id, timeout=10)


def derive_orbital_params(line1: str, line2: str) -> dict:
    """
    Derive apogee, perigee, period, and inclination from a TLE, using the
    same formulas standard SGP4-based TLE tools use. Verified against a real ISS TLE
    (see conversation history) — output matched ISS's documented orbit
    (~411-417km altitude, 92.85min period, 51.64deg inclination).
    """
    ts = load.timescale()
    sat = EarthSatellite(line1, line2, "TEMP", ts)

    n = sat.model.no_kozai / 60.0  # mean motion, rad/s
    e = sat.model.ecco             # eccentricity
    a = (MU_EARTH / n**2) ** (1 / 3)  # semi-major axis, km

    apogee_km = a * (1 + e) - EARTH_RADIUS_KM
    perigee_km = a * (1 - e) - EARTH_RADIUS_KM
    period_min = (2 * np.pi / n) / 60
    inclination_deg = np.degrees(sat.model.inclo)

    # Also compute current live position (nice for the UI map view).
    # SAFETY CHECK: SGP4 propagation accuracy degrades significantly the
    # further "now" is from the TLE's own epoch. A genuinely live-fetched
    # TLE (KeepTrack refreshes its catalog at least hourly) will always be fresh,
    # but if this function is ever called with a stale/cached TLE, flag it
    # rather than silently returning nonsense position data.
    t = ts.now()
    tle_age_days = abs((t - sat.epoch))
    position_reliable = tle_age_days < 7

    if position_reliable:
        geocentric = sat.at(t)
        subpoint = geocentric.subpoint()
        current_lat = round(subpoint.latitude.degrees, 4)
        current_lon = round(subpoint.longitude.degrees, 4)
        current_alt = round(subpoint.elevation.km, 2)
    else:
        current_lat = current_lon = current_alt = None

    return {
        "apogee_km": round(apogee_km, 2),
        "perigee_km": round(perigee_km, 2),
        "period_min": round(period_min, 2),
        "inclination_deg": round(inclination_deg, 4),
        "early_bstar": float(sat.model.bstar),
        "early_mean_motion_dot": float(sat.model.ndot),
        "current_latitude": current_lat,
        "current_longitude": current_lon,
        "current_altitude_km": current_alt,
        "tle_epoch": sat.epoch.utc_strftime(),
        "tle_age_days": round(tle_age_days, 2),
        "position_reliable": position_reliable,
    }


def get_live_orbital_state(norad_id: int) -> dict:
    """
    Full pipeline: fetch live TLE -> derive current orbital parameters.
    This is the function the Streamlit app calls when a user enters a
    NORAD ID to get a live-data-driven lifetime prediction.

    IMPORTANT: this also returns the raw TLE lines (tle_line1/tle_line2)
    and object_name. Previous versions of downstream code (the path
    evaluation orchestrator) assumed these keys existed on this dict and
    silently got empty strings when they didn't -- that meant conjunction
    analysis for real satellites was silently propagating garbage
    satellites. Keep these keys present; do not remove them.
    """
    name, line1, line2 = fetch_live_tle(norad_id)
    params = derive_orbital_params(line1, line2)
    params["object_name"] = name
    params["norad_id"] = norad_id
    params["tle_line1"] = line1
    params["tle_line2"] = line2
    return params


if __name__ == "__main__":
    # Quick manual test — run this on a machine with real internet access
    # (not inside a restricted sandbox) to confirm the live fetch works.
    test_id = 25544  # ISS
    try:
        state = get_live_orbital_state(test_id)
        print(f"Live orbital state for {state['object_name']} (NORAD {test_id}):")
        for k, v in state.items():
            print(f"  {k}: {v}")
    except Exception as e:
        print(f"Fetch failed (expected if running in a restricted sandbox): {e}")
        print("Run this script on an unrestricted machine to test the live fetch.")
