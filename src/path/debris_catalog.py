"""
debris_catalog.py — Real, live debris/tracked-object catalog for path
evaluation. Replaces the placeholder that used to live inside
orbital_path_analyzer.py (query_debris_in_orbital_band used to just
`warn()` and return an empty list -- it never actually fetched anything).

WHERE THE DATA COMES FROM:
The KeepTrack API (https://api.keeptrack.space/v4/docs). This module used
to query CelesTrak's GP API directly by GROUP; that has been replaced with
KeepTrack's bulk `/v4/sats/brief` catalog endpoint, filtered locally into
the same logical groups (see src/services/keeptrack_client.py's
GROUP_FILTERS). Every object returned here is a real, currently tracked
object with a real NORAD ID -- nothing here is synthetic.

REQUIRES: a KEEPTRACK_API_KEY environment variable (free key from
https://keeptrack.space). See src/services/keeptrack_client.py for details.

CACHING: fetching "active" alone is ~10,000+ objects. To avoid re-hitting
KeepTrack on every call within a single run, the bulk catalog pull is
cached in-memory for the lifetime of the process (see
keeptrack_client.fetch_all_satellites_brief). This is a correctness-neutral
perf optimization -- call clear_cache() if you need a fresh pull within
the same process (e.g., long-running server).
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from skyfield.api import EarthSatellite, load

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services import keeptrack_client

MU_EARTH = 398600.4418  # km^3/s^2
EARTH_RADIUS_KM = 6378.135

# Logical groups: broad active-payload coverage plus several well-documented
# real debris fields from known break-up/ASAT events. These used to be sent
# to CelesTrak as `?GROUP=<name>`; now they're keys into
# keeptrack_client.GROUP_FILTERS and are matched locally against the bulk
# KeepTrack catalog. Kept identical to live_collision_risk.py's list for
# consistency.
DEFAULT_GROUPS = [
    "active",              # all active payloads
    "cosmos-1408-debris",  # real debris field, 2021 Russian ASAT test
    "fengyun-1c-debris",   # real debris field, 2007 Chinese ASAT test
    "iridium-33-debris",   # real debris field, 2009 Iridium-Cosmos collision
    "cosmos-2251-debris",  # real debris field, 2009 Iridium-Cosmos collision
]


def clear_cache() -> None:
    """Drop the cached KeepTrack bulk catalog, forcing a fresh fetch next call."""
    keeptrack_client.clear_cache()


def fetch_group_tles(group: str, timeout: int = 90) -> List[Tuple[str, str, str]]:
    """
    Pull all current TLEs for a logical debris/payload group from KeepTrack.

    Returns a list of (object_name, line1, line2) tuples. Raises the
    underlying requests exception on network failure -- callers decide
    whether to treat that as fatal or as "skip this group".
    """
    objects = keeptrack_client.fetch_group_tles(group, timeout=timeout)
    if not objects:
        raise ValueError(
            f"KeepTrack returned no parseable TLEs for group '{group}'. "
            f"Check that KEEPTRACK_API_KEY is set and valid, and that the "
            f"group's local filter in keeptrack_client.GROUP_FILTERS still "
            f"matches real object names in the current catalog."
        )
    return objects


def fetch_catalog(groups: Optional[List[str]] = None) -> List[Tuple[str, str, str]]:
    """
    Fetch and combine TLEs across multiple logical KeepTrack groups.
    Groups that fail to fetch are skipped with a warning rather than
    aborting the whole catalog pull (one dead group name shouldn't take
    down every other group).
    """
    if groups is None:
        groups = DEFAULT_GROUPS

    combined: List[Tuple[str, str, str]] = []
    errors: List[str] = []
    for group in groups:
        try:
            combined.extend(fetch_group_tles(group))
        except Exception as e:
            errors.append(f"{group}: {e}")
            warnings.warn(f"Could not fetch debris group '{group}': {e}")

    if not combined and errors:
        raise RuntimeError(
            "Failed to fetch ANY debris group. This usually means no "
            f"network access to api.keeptrack.space, or a missing/invalid "
            f"KEEPTRACK_API_KEY. Errors: {errors}"
        )

    return combined


def _orbital_regime_of_tle(line1: str, line2: str, ts) -> Tuple[float, float]:
    """Return (mean_altitude_km, inclination_deg) for a single TLE, or
    raise if the TLE can't be parsed / propagated."""
    sat = EarthSatellite(line1, line2, "TEMP", ts)
    n = sat.model.no_kozai / 60.0  # rad/s
    a = (MU_EARTH / n**2) ** (1 / 3)
    mean_alt = a - EARTH_RADIUS_KM
    incl = np.degrees(sat.model.inclo)
    return mean_alt, incl


def filter_by_orbital_regime(
    objects: List[Tuple[str, str, str]],
    perigee_km: float,
    apogee_km: float,
    inclination_deg: float,
    altitude_tolerance_km: float = 100.0,
    inclination_tolerance_deg: float = 10.0,
    ts=None,
) -> List[Tuple[str, str, str]]:
    """
    Cheap pre-filter: cut a large real catalog down to objects in a
    similar altitude band + inclination before doing expensive
    per-object propagation for conjunction search.
    """
    if ts is None:
        ts = load.timescale()

    target_mean_alt = (perigee_km + apogee_km) / 2
    relevant = []
    for name, l1, l2 in objects:
        try:
            mean_alt, incl = _orbital_regime_of_tle(l1, l2, ts)
        except Exception:
            continue  # unparsable TLE (decayed/malformed); skip, don't crash the batch
        if (abs(mean_alt - target_mean_alt) <= altitude_tolerance_km and
                abs(incl - inclination_deg) <= inclination_tolerance_deg):
            relevant.append((name, l1, l2))
    return relevant


def to_debris_dicts(objects: List[Tuple[str, str, str]]) -> List[Dict]:
    """Convert (name, line1, line2) tuples into the dict format the
    conjunction-analysis code expects: name, tle_line1, tle_line2, norad_id."""
    result = []
    for name, l1, l2 in objects:
        try:
            norad_id = int(l1.split()[1].rstrip("U"))
        except (IndexError, ValueError):
            norad_id = None
        result.append({
            "name": name,
            "tle_line1": l1,
            "tle_line2": l2,
            "norad_id": norad_id,
        })
    return result


def get_debris_catalog(
    perigee_km: float,
    apogee_km: float,
    inclination_deg: float,
    groups: Optional[List[str]] = None,
    altitude_tolerance_km: float = 100.0,
    inclination_tolerance_deg: float = 10.0,
    max_results: int = 200,
    exclude_norad_id: Optional[int] = None,
) -> List[Dict]:
    """
    High-level convenience function: fetch real tracked objects, filter to
    a similar orbital regime, and return them ready for conjunction
    analysis (list of dicts with name/tle_line1/tle_line2/norad_id).

    This is what orbital_path_analyzer.py calls when no debris_catalog is
    supplied by the caller -- i.e. this is the function that makes both
    the operational and hypothetical workflows actually work without the
    user having to hand-supply debris data.
    """
    raw = fetch_catalog(groups)
    filtered = filter_by_orbital_regime(
        raw, perigee_km, apogee_km, inclination_deg,
        altitude_tolerance_km, inclination_tolerance_deg,
    )
    catalog = to_debris_dicts(filtered)

    if exclude_norad_id is not None:
        catalog = [d for d in catalog if d.get("norad_id") != exclude_norad_id]

    return catalog[:max_results]


if __name__ == "__main__":
    print("Fetching real debris catalog near ISS orbit (500km, 51.6deg)...")
    try:
        catalog = get_debris_catalog(
            perigee_km=400, apogee_km=420, inclination_deg=51.6,
        )
        print(f"Found {len(catalog)} real tracked objects in a similar orbital regime.")
        for obj in catalog[:5]:
            print(f"  {obj['name']} (NORAD {obj['norad_id']})")
    except Exception as e:
        print(f"Fetch failed (expected if running in a restricted sandbox): {e}")
        print("Run this on a machine with normal internet access to api.keeptrack.space, "
              "with a valid KEEPTRACK_API_KEY set.")
