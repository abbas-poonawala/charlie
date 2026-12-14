"""
Physics-based association screening for conjunction analysis.

A NORAD catalog number identifies a tracked orbit, not necessarily an
independent physical spacecraft. Large on-orbit structures (for example the
ISS and its catalogued modules) can have multiple NORAD IDs. Treating those
IDs as independent collision threats creates false CRITICAL conjunctions.

This module intentionally does not rely on object names. It uses the orbital
state and relative motion of two propagated TLEs to identify objects that are
co-located and moving together over a short window.

The test is conservative: two objects are treated as members of the same
physical/co-located association only when all of the following hold:
  * semi-major axes are nearly identical;
  * eccentricity and inclination are nearly identical; and
  * propagated relative position and relative velocity remain small.

This cannot prove physical identity from TLEs alone. It establishes a
physics-based "co-located association" suitable for excluding attached /
co-moving catalog records from collision screening.
"""

from typing import Optional, Tuple

import numpy as np

MU_EARTH = 398600.4418  # km^3 / s^2

ASSOCIATION_MAX_A_DELTA_KM = 5.0
ASSOCIATION_MAX_ECC_DELTA = 0.001
ASSOCIATION_MAX_INCLINATION_DELTA_DEG = 0.25
ASSOCIATION_MAX_RELATIVE_DISTANCE_KM = 10.0
ASSOCIATION_MAX_RELATIVE_SPEED_KM_S = 0.05
ASSOCIATION_WINDOW_HOURS = 2.0
ASSOCIATION_SAMPLE_MINUTES = 5.0


def _semi_major_axis_km(sat) -> float:
    n_rad_s = float(sat.model.no_kozai) / 60.0
    return float((MU_EARTH / n_rad_s**2) ** (1.0 / 3.0))


def orbital_similarity(sat1, sat2) -> Tuple[float, float, float]:
    """Return (|Δa| km, |Δe|, |Δi| degrees) from the two TLEs."""
    a_delta = abs(_semi_major_axis_km(sat1) - _semi_major_axis_km(sat2))
    e_delta = abs(float(sat1.model.ecco) - float(sat2.model.ecco))
    i_delta = abs(np.degrees(float(sat1.model.inclo) - float(sat2.model.inclo)))
    return a_delta, e_delta, i_delta


def _relative_motion_metrics(sat1, sat2, ts) -> Optional[Tuple[float, float]]:
    """Return (max separation km, max relative speed km/s) over 2 hours."""
    now = ts.now()
    n_steps = max(2, int(ASSOCIATION_WINDOW_HOURS * 60 / ASSOCIATION_SAMPLE_MINUTES) + 1)
    offsets = np.arange(n_steps) * (ASSOCIATION_SAMPLE_MINUTES / (24 * 60))
    times = ts.tt_jd(now.tt + offsets)

    try:
        g1 = sat1.at(times)
        g2 = sat2.at(times)
    except Exception:
        return None

    pos1 = np.asarray(g1.position.km)
    pos2 = np.asarray(g2.position.km)
    vel1 = np.asarray(g1.velocity.km_per_s)
    vel2 = np.asarray(g2.velocity.km_per_s)

    if not (np.all(np.isfinite(pos1)) and np.all(np.isfinite(pos2))):
        return None
    if not (np.all(np.isfinite(vel1)) and np.all(np.isfinite(vel2))):
        return None

    separations = np.linalg.norm(pos1 - pos2, axis=0)
    relative_speeds = np.linalg.norm(vel1 - vel2, axis=0)
    return float(np.max(separations)), float(np.max(relative_speeds))


def is_co_located_association(sat1, sat2, ts) -> bool:
    """Return True when two TLEs behave like a co-located physical association."""
    try:
        a_delta, e_delta, i_delta = orbital_similarity(sat1, sat2)
    except Exception:
        return False

    if a_delta > ASSOCIATION_MAX_A_DELTA_KM:
        return False
    if e_delta > ASSOCIATION_MAX_ECC_DELTA:
        return False
    if i_delta > ASSOCIATION_MAX_INCLINATION_DELTA_DEG:
        return False

    metrics = _relative_motion_metrics(sat1, sat2, ts)
    if metrics is None:
        return False

    max_distance_km, max_relative_speed_km_s = metrics
    return (
        max_distance_km <= ASSOCIATION_MAX_RELATIVE_DISTANCE_KM
        and max_relative_speed_km_s <= ASSOCIATION_MAX_RELATIVE_SPEED_KM_S
    )
