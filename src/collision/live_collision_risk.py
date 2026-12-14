#!/usr/bin/env python3
"""
live_collision_risk.py – Collision risk via KeepTrack TLE geometric screening.

Space-Track CDM API support has been removed. This module exclusively uses
KeepTrack TLE data (https://api.keeptrack.space) to screen for close
approaches and compute a geometric risk proxy. No Space-Track credentials
are required, but a free KEEPTRACK_API_KEY environment variable is (see
src/services/keeptrack_client.py).
"""

import json
import argparse
import logging
import sys
from datetime import timedelta
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from skyfield.api import EarthSatellite, load

# Allow this module to be run both as a package and directly as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.path.physical_association import is_co_located_association
from src.services import keeptrack_client

# ------------------------------
# Logging
# ------------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ------------------------------
# Constants
# ------------------------------
MU_EARTH = 398600.4418
EARTH_RADIUS_KM = 6378.135

# KeepTrack (bulk-catalog-derived) group catalog to screen against.
CELESTRAK_GROUPS = [
    "active",
    "stations",
    "cosmos-1408-debris",
    "fengyun-1c-debris",
    "iridium-33-debris",
    "cosmos-2251-debris",
]

# ------------------------------
# Dynamic path resolution
# ------------------------------
def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent

# ------------------------------
# KeepTrack TLE helpers
# ------------------------------
def fetch_tle_by_norad_id(norad_id: int) -> Tuple[str, str, str]:
    """Fetch the current TLE for a NORAD catalog ID from KeepTrack."""
    return keeptrack_client.fetch_tle_by_norad_id(norad_id, timeout=20)


def fetch_keeptrack_group(group: str, session=None) -> List[Tuple[str, str, str]]:
    """
    Pull all TLE sets for a logical group from KeepTrack's bulk catalog.
    Returns a list of (name, line1, line2) tuples. `session` is accepted
    for backward compatibility with callers but is unused -- KeepTrack
    fetches go through the shared, cached keeptrack_client module instead.
    """
    return keeptrack_client.fetch_group_tles(group, timeout=60)

# ------------------------------
# TLE geometric screening
# ------------------------------
def screen_with_tles(target_norad: int, window_hours: int = 24, step_minutes: int = 10) -> pd.DataFrame:
    """
    Use KeepTrack TLEs to find close approaches to *target_norad*.

    For each object in the KeepTrack catalog groups that shares a similar
    orbital regime (altitude ±100 km, inclination ±10°), propagate both
    orbits over the requested window and record the minimum separation,
    time of closest approach (TCA), and a geometric risk proxy.

    Parameters
    ----------
    target_norad : int
        NORAD catalog number of the satellite to screen.
    window_hours : int
        Propagation window length in hours (default 24).
    step_minutes : int
        Propagation time step in minutes (default 10).

    Returns
    -------
    pd.DataFrame
        Columns: object_name, norad_id, min_distance_km, tca, risk_proxy.
        Sorted by risk_proxy descending (highest risk first).
    """
    ts = load.timescale()

    # --- Target TLE ---
    logger.info(f"Fetching TLE for target NORAD {target_norad} from KeepTrack...")
    name, l1, l2 = fetch_tle_by_norad_id(target_norad)
    target_sat = EarthSatellite(l1, l2, name, ts)

    # Orbital regime of target
    n_target = target_sat.model.no_kozai / 60.0          # rad/s
    a_target = (MU_EARTH / n_target ** 2) ** (1 / 3)    # km
    target_mean_alt = a_target - EARTH_RADIUS_KM
    target_incl = np.degrees(target_sat.model.inclo)
    logger.info(f"Target: alt={target_mean_alt:.1f} km, incl={target_incl:.1f}°")

    # --- Pull catalog from KeepTrack ---
    all_objects: List[Tuple[str, str, str]] = []
    for group in CELESTRAK_GROUPS:
        logger.info(f"Fetching KeepTrack group: {group}")
        group_objects = fetch_keeptrack_group(group)
        all_objects.extend(group_objects)

    # Deduplicate by NORAD ID (first occurrence wins)
    seen: set = set()
    unique_objects: List[Tuple[str, str, str]] = []
    for obj in all_objects:
        try:
            norad = int(obj[1][2:7].strip().lstrip("0") or "0")
        except Exception:
            continue
        if norad not in seen:
            seen.add(norad)
            unique_objects.append(obj)

    logger.info(f"Total unique objects from KeepTrack catalog: {len(unique_objects)}")

    # --- Pre-filter by orbital regime ---
    relevant = []
    for obj_name, ol1, ol2 in unique_objects:
        try:
            sat = EarthSatellite(ol1, ol2, obj_name, ts)
            n = sat.model.no_kozai / 60.0
            a = (MU_EARTH / n ** 2) ** (1 / 3)
            mean_alt = a - EARTH_RADIUS_KM
            incl = np.degrees(sat.model.inclo)
            if (abs(mean_alt - target_mean_alt) <= 100 and
                    abs(incl - target_incl) <= 10):
                norad = int(ol1[2:7].strip().lstrip("0") or "0")
                if norad != target_norad:
                    # Multiple NORAD records can belong to one physical
                    # structure (for example ISS modules). Do not score a
                    # co-located/co-moving association as a collision threat.
                    if is_co_located_association(target_sat, sat, ts):
                        logger.info("Excluding co-located association: %s (NORAD %s)", obj_name, norad)
                        continue
                    relevant.append((obj_name, norad, sat))
        except Exception:
            continue

    logger.info(f"Objects in similar orbital regime: {len(relevant)}")

    # --- Propagate and compute closest approach ---
    now = ts.now()
    time_steps = [now + timedelta(minutes=m) for m in range(0, window_hours * 60, step_minutes)]
    target_positions = [target_sat.at(t).position.km for t in time_steps]

    results = []
    for obj_name, norad, sat in relevant:
        try:
            sat_positions = [sat.at(t).position.km for t in time_steps]
            distances = [
                np.linalg.norm(np.array(tp) - np.array(sp))
                for tp, sp in zip(target_positions, sat_positions)
            ]
            min_dist = min(distances)
            min_idx = distances.index(min_dist)
            tca_str = time_steps[min_idx].utc_strftime("%Y-%m-%d %H:%M UTC")

            # Relative speed at TCA (finite-difference over one step)
            if 0 < min_idx < len(time_steps) - 1:
                dt = step_minutes * 60.0
                rel_tca = np.array(target_positions[min_idx]) - np.array(sat_positions[min_idx])
                rel_prev = np.array(target_positions[min_idx - 1]) - np.array(sat_positions[min_idx - 1])
                rel_speed = np.linalg.norm((rel_tca - rel_prev) / dt)
            else:
                rel_speed = 0.0

            risk_proxy = rel_speed / (min_dist ** 2 + 0.01)
            results.append({
                "object_name": obj_name,
                "norad_id": norad,
                "min_distance_km": round(min_dist, 2),
                "tca": tca_str,
                "risk_proxy": round(risk_proxy, 6),
            })
        except Exception:
            continue

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("risk_proxy", ascending=False).reset_index(drop=True)
    return df

# ------------------------------
# Output formatters
# ------------------------------
def format_table(df: pd.DataFrame, satellite_name: str = None, norad_id: int = None) -> str:
    if df.empty:
        return "No close approaches found."

    header = "Collision Risk Report (KeepTrack TLE Screening)"
    if satellite_name:
        header += f" – {satellite_name}"
    if norad_id:
        header += f" (NORAD {norad_id})"
    header += f" | {len(df)} objects screened"

    lines = [header, "=" * 80]
    for i, (_, row) in enumerate(df.iterrows(), 1):
        risk_proxy = row["risk_proxy"]
        # Qualitative bands based on geometric risk proxy magnitude
        if risk_proxy >= 1e-3:
            risk_label = "🔴 HIGH"
        elif risk_proxy >= 1e-4:
            risk_label = "🟡 MODERATE"
        else:
            risk_label = "🟢 LOW"

        lines.append(f"{i}. {row['object_name']} (NORAD {row['norad_id']})")
        lines.append(
            f"   Min distance = {row['min_distance_km']:.2f} km  |  "
            f"Risk proxy = {risk_proxy:.4e}  {risk_label}"
        )
        lines.append(f"   TCA = {row['tca']}")
        lines.append("-" * 40)
    return "\n".join(lines)

# ------------------------------
# Main
# ------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Live collision risk screening using KeepTrack TLE data."
    )
    parser.add_argument("--norad", required=True, type=int,
                        help="NORAD catalog ID of the target satellite.")
    parser.add_argument("--window", type=int, default=24,
                        help="Propagation window in hours (default: 24).")
    parser.add_argument("--step", type=int, default=10,
                        help="Time step in minutes (default: 10).")
    parser.add_argument("--format", choices=["table", "json"], default="table",
                        help="Output format.")
    args = parser.parse_args()

    df = screen_with_tles(
        target_norad=args.norad,
        window_hours=args.window,
        step_minutes=args.step,
    )

    if df.empty:
        print("No close approaches found in TLE screening.")
        return

    if args.format == "json":
        print(json.dumps({
            "mode": "KeepTrack-TLE",
            "target_norad": args.norad,
            "threats": df.to_dict(orient="records"),
        }, indent=2))
    else:
        print(format_table(df, satellite_name=f"NORAD {args.norad}", norad_id=args.norad))


if __name__ == "__main__":
    main()