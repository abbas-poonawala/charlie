"""
orbital_path_analyzer.py — Satellite Path Evaluation & Conjunction Analysis

Core logic for evaluating whether a satellite (real or hypothetical) is
threatened by debris, or whether a hypothetical path is safe.

Two primary workflows, both implemented for real here (neither is a stub):

  1. OPERATIONAL (real satellite): build an EarthSatellite from a REAL,
     live-fetched TLE (see orbital_path_simulator.py, which supplies the
     TLE lines from live_tracking.fetch_live_tle). Query the real debris
     catalog (debris_catalog.py -> KeepTrack API). Propagate both
     forward and compute minimum approach distance (MAD) per conjunction.

  2. HYPOTHETICAL (path planning): user provides orbital parameters
     (perigee, apogee, inclination). Build a satellite object directly
     from those elements using sgp4's Satrec.sgp4init (NOT a hand-built
     TLE string -- see build_hypothetical_satellite() docstring for why).
     Query the same real debris catalog and run the same conjunction
     pipeline.

FIXED BUG (previous version): evaluate_hypothetical_path() used to build
a synthetic TLE by hand-formatting a fixed-width TLE string. TLE's
fixed-width column format is easy to get subtly wrong (wrong column
alignment, missing checksum, mean-motion field not actually derived from
perigee/apogee at all -- the old code never set mean motion from the
requested altitude, so the "hypothetical" orbit's altitude was silently
ignored). This produced either parse errors or, worse, a satellite that
propagated to physically wrong positions without raising any error. This
file now builds hypothetical satellites via sgp4init() directly from
computed orbital elements, the same technique already validated in
proximity_screening.py.

No maneuver prediction; passive orbital mechanics only. Active objects
(ISS, Starlink, etc.) are identified and flagged upstream (in
orbital_path_simulator.py / predict_live.py); this module doesn't care
whether the target is active -- conjunction geometry is the same either
way, it's only the *lifetime* prediction that active status invalidates.
"""

import warnings
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from skyfield.api import EarthSatellite, load

from src.path import debris_catalog
from src.path.physical_association import is_co_located_association

MU_EARTH = 398600.4418  # km^3/s^2
EARTH_RADIUS_KM = 6378.135
CLOSE_APPROACH_THRESHOLD_KM = 10  # Flag any conjunction within 10 km as "close"
COLLISION_RISK_THRESHOLD_KM = 2   # Flag within 2 km as "critical"


class OrbitConjunction:
    """Represents a single conjunction event between two objects."""

    def __init__(
        self,
        object_1_name: str,
        object_1_norad,
        object_2_name: str,
        object_2_norad,
        tca: datetime,  # Time of Closest Approach
        mad_km: float,  # Minimum Approach Distance
        object_1_altitude_km: float,
        object_2_altitude_km: float,
        object_1_velocity_kms: float,
        object_2_velocity_kms: float,
    ):
        self.object_1_name = object_1_name
        self.object_1_norad = object_1_norad
        self.object_2_name = object_2_name
        self.object_2_norad = object_2_norad
        self.tca = tca
        self.mad_km = mad_km
        self.object_1_altitude_km = object_1_altitude_km
        self.object_2_altitude_km = object_2_altitude_km
        self.object_1_velocity_kms = object_1_velocity_kms
        self.object_2_velocity_kms = object_2_velocity_kms

    @property
    def risk_level(self) -> str:
        """Simple heuristic risk classification based on distance.
        NOTE: this is geometric proximity screening, not a calibrated
        collision probability -- see proximity_screening.py's module
        docstring for why the two must never be conflated."""
        if self.mad_km < COLLISION_RISK_THRESHOLD_KM:
            return "CRITICAL"
        elif self.mad_km < CLOSE_APPROACH_THRESHOLD_KM:
            return "HIGH"
        else:
            return "MODERATE"

    def to_dict(self) -> dict:
        return {
            "object_1_name": self.object_1_name,
            "object_1_norad": self.object_1_norad,
            "object_2_name": self.object_2_name,
            "object_2_norad": self.object_2_norad,
            "tca": self.tca,
            "mad_km": round(self.mad_km, 3),
            "object_1_altitude_km": round(self.object_1_altitude_km, 2),
            "object_2_altitude_km": round(self.object_2_altitude_km, 2),
            "object_1_velocity_kms": round(self.object_1_velocity_kms, 3),
            "object_2_velocity_kms": round(self.object_2_velocity_kms, 3),
            "risk_level": self.risk_level,
        }


def build_hypothetical_satellite(
    perigee_km: float,
    apogee_km: float,
    inclination_deg: float,
    ts,
    name: str = "HYPOTHETICAL_SAT",
    raan_deg: float = 0.0,
    arg_perigee_deg: float = 0.0,
    mean_anomaly_deg: float = 0.0,
    satnum: int = 99999,
):
    """
    Construct a propagatable EarthSatellite for a HYPOTHETICAL orbit from
    candidate design parameters, epoched to right now.

    Uses sgp4's Satrec.sgp4init directly (numeric orbital elements) rather
    than hand-formatting a TLE string. TLE's strict fixed-width format is
    easy to get subtly wrong (see module docstring for the exact bug this
    replaced). Raises ValueError for physically invalid inputs (apogee <
    perigee, negative altitude, etc.) instead of silently producing a bad
    orbit.
    """
    from sgp4.api import Satrec, WGS72

    if apogee_km < perigee_km:
        raise ValueError(
            f"apogee_km ({apogee_km}) must be >= perigee_km ({perigee_km})."
        )
    if perigee_km <= -EARTH_RADIUS_KM:
        raise ValueError(f"perigee_km ({perigee_km}) is below Earth's center; invalid orbit.")
    if not (0.0 <= inclination_deg <= 180.0):
        raise ValueError(f"inclination_deg ({inclination_deg}) must be in [0, 180].")

    a_km = (perigee_km + apogee_km) / 2 + EARTH_RADIUS_KM
    ecc = (apogee_km - perigee_km) / (apogee_km + perigee_km + 2 * EARTH_RADIUS_KM)
    incl_rad = np.radians(inclination_deg)
    raan_rad = np.radians(raan_deg)
    argp_rad = np.radians(arg_perigee_deg)
    ma_rad = np.radians(mean_anomaly_deg)
    no_kozai = np.sqrt(MU_EARTH / a_km**3) * 60  # mean motion, rad/min

    now = ts.now()
    # sgp4init wants epoch as days since 1949-12-31 00:00 UTC (JD 2433281.5)
    epoch_days = now.tt - 2433281.5

    satrec = Satrec()
    satrec.sgp4init(
        WGS72, "i",
        satnum,
        epoch_days,
        0.0,        # bstar (assume negligible drag for a clean design comparison)
        0.0,        # ndot (unused in SGP4, legacy field)
        0.0,        # nddot (unused in SGP4, legacy field)
        ecc,
        argp_rad,
        incl_rad,
        ma_rad,
        no_kozai,
        raan_rad,
    )
    sat = EarthSatellite.from_satrec(satrec, ts)
    sat.name = name

    # Sanity check: propagate once right now and make sure we didn't just
    # build a NaN-producing satellite (this exact failure mode -- silent
    # NaN positions from a malformed element set -- is the documented
    # reason this function exists instead of a hand-built TLE string).
    test_pos = sat.at(now).position.km
    if not np.all(np.isfinite(test_pos)):
        raise ValueError(
            "Hypothetical satellite propagated to a non-finite position. "
            f"Inputs: perigee={perigee_km}km apogee={apogee_km}km "
            f"inclination={inclination_deg}deg. Check for degenerate orbital "
            "elements (e.g. eccentricity >= 1)."
        )

    return sat


class OrbitalPathAnalyzer:
    """
    Main API for conjunction analysis and path evaluation. Both the
    operational (real satellite) and hypothetical (candidate orbit)
    workflows funnel through the same conjunction engine
    (_propagate_min_distance / compute_conjunction_for_satellites), so a
    fix to the propagation logic fixes both workflows at once.
    """

    def __init__(self):
        self.ts = load.timescale()

    # ------------------------------------------------------------------
    # Core propagation / conjunction engine
    # ------------------------------------------------------------------

    def _propagate_min_distance(
        self,
        sat1: EarthSatellite,
        sat2: EarthSatellite,
        search_duration_days: float,
        sample_interval_minutes: float,
    ) -> Optional[dict]:
        """
        Vectorized minimum-distance search between two already-built
        EarthSatellite objects over a time window. Returns None if
        propagation fails outright (e.g. one satellite's elements are
        unusable), otherwise a dict with the closest-approach state.
        """
        now = self.ts.now()
        dt_days = sample_interval_minutes / (24 * 60)
        n_steps = max(1, int(search_duration_days / dt_days))
        offsets = np.arange(n_steps) * dt_days
        times = self.ts.tt_jd(now.tt + offsets)

        try:
            geo1 = sat1.at(times)
            geo2 = sat2.at(times)
        except Exception as e:
            warnings.warn(f"Propagation failed: {e}")
            return None

        pos1 = geo1.position.km  # shape (3, n_steps)
        pos2 = geo2.position.km
        if not (np.all(np.isfinite(pos1)) and np.all(np.isfinite(pos2))):
            warnings.warn("Non-finite position encountered during propagation.")
            return None

        distances = np.linalg.norm(pos1 - pos2, axis=0)
        min_idx = int(np.argmin(distances))
        min_distance_km = float(distances[min_idx])

        vel1 = geo1.velocity.km_per_s
        vel2 = geo2.velocity.km_per_s
        speed1 = float(np.linalg.norm(vel1[:, min_idx]))
        speed2 = float(np.linalg.norm(vel2[:, min_idx]))

        alt1 = float(np.linalg.norm(pos1[:, min_idx]) - EARTH_RADIUS_KM)
        alt2 = float(np.linalg.norm(pos2[:, min_idx]) - EARTH_RADIUS_KM)

        tca = times[min_idx].utc_datetime()

        return {
            "tca": tca,
            "mad_km": min_distance_km,
            "altitude_1_km": alt1,
            "altitude_2_km": alt2,
            "velocity_1_kms": speed1,
            "velocity_2_kms": speed2,
        }

    def compute_conjunction_for_satellites(
        self,
        sat1: EarthSatellite,
        sat1_name: str,
        sat1_norad,
        sat2: EarthSatellite,
        sat2_name: str,
        sat2_norad,
        search_duration_days: float = 7.0,
        sample_interval_minutes: float = 1.0,
    ) -> Optional[OrbitConjunction]:
        """Compute closest approach between two pre-built EarthSatellite
        objects. This is the shared core both real-TLE and hypothetical
        satellites funnel through."""
        result = self._propagate_min_distance(
            sat1, sat2, search_duration_days, sample_interval_minutes
        )
        if result is None:
            return None

        return OrbitConjunction(
            object_1_name=sat1_name,
            object_1_norad=sat1_norad,
            object_2_name=sat2_name,
            object_2_norad=sat2_norad,
            tca=result["tca"],
            mad_km=result["mad_km"],
            object_1_altitude_km=result["altitude_1_km"],
            object_2_altitude_km=result["altitude_2_km"],
            object_1_velocity_kms=result["velocity_1_kms"],
            object_2_velocity_kms=result["velocity_2_kms"],
        )

    def compute_conjunction(
        self,
        tle1_line1: str,
        tle1_line2: str,
        tle1_name: str,
        tle2_line1: str,
        tle2_line2: str,
        tle2_name: str,
        search_duration_days: float = 7.0,
        sample_interval_minutes: float = 1.0,
    ) -> Optional[OrbitConjunction]:
        """Compute the minimum approach distance between two REAL
        satellites given as TLE line pairs."""
        try:
            sat1 = EarthSatellite(tle1_line1, tle1_line2, tle1_name, self.ts)
            sat2 = EarthSatellite(tle2_line1, tle2_line2, tle2_name, self.ts)
        except Exception as e:
            warnings.warn(f"TLE parse error: {e}")
            return None

        norad1 = self._extract_norad(tle1_line1)
        norad2 = self._extract_norad(tle2_line1)

        return self.compute_conjunction_for_satellites(
            sat1, tle1_name, norad1,
            sat2, tle2_name, norad2,
            search_duration_days, sample_interval_minutes,
        )

    @staticmethod
    def _extract_norad(tle_line1: str) -> Optional[int]:
        try:
            return int(tle_line1.split()[1].rstrip("U"))
        except (IndexError, ValueError):
            return None

    # ------------------------------------------------------------------
    # Debris catalog access (now a real implementation, not a placeholder)
    # ------------------------------------------------------------------

    def query_debris_in_orbital_band(
        self,
        perigee_km: float,
        apogee_km: float,
        inclination_deg: float,
        max_results: int = 50,
        altitude_tolerance_km: float = 100.0,
        inclination_tolerance_deg: float = 10.0,
        exclude_norad_id: Optional[int] = None,
    ) -> List[Dict]:
        """
        Query a REAL, live debris catalog (KeepTrack API, via
        debris_catalog.py) for objects orbiting in a similar altitude
        band and inclination. This used to be a placeholder that always
        returned an empty list; it now actually fetches real data.

        Returns a list of dicts with keys: name, tle_line1, tle_line2,
        norad_id. Raises the underlying network exception on total
        failure (all groups unreachable) so callers can distinguish
        "no nearby objects found" (empty list) from "couldn't reach
        KeepTrack at all" (exception).
        """
        return debris_catalog.get_debris_catalog(
            perigee_km, apogee_km, inclination_deg,
            altitude_tolerance_km=altitude_tolerance_km,
            inclination_tolerance_deg=inclination_tolerance_deg,
            max_results=max_results,
            exclude_norad_id=exclude_norad_id,
        )

    def compute_debris_conjunctions(
        self,
        target_sat: EarthSatellite,
        target_name: str,
        target_norad,
        debris_catalog_list: List[Dict],
        search_duration_days: float = 7.0,
        sample_interval_minutes: float = 5.0,
        top_n: int = 10,
        return_associated: bool = False,
    ):
        """
        Compute conjunctions between a target satellite (already built as
        an EarthSatellite -- real or hypothetical, doesn't matter which)
        and a list of real tracked catalog objects. Catalog records that
        are physically co-located with the target are excluded before risk
        classification. Results are ranked by minimum approach
        distance, ascending (closest first).
        """
        conjunctions = []
        associated_objects = []

        for debris in debris_catalog_list:
            l1 = debris.get("tle_line1", "")
            l2 = debris.get("tle_line2", "")
            name = debris.get("name", "UNKNOWN")
            norad = debris.get("norad_id")

            if not l1 or not l2:
                continue  # malformed catalog entry; skip rather than crash the batch

            try:
                debris_sat = EarthSatellite(l1, l2, name, self.ts)
            except Exception as e:
                warnings.warn(f"Could not parse TLE for debris object '{name}': {e}")
                continue

            # A single physical object can have multiple NORAD records.
            # Before classifying proximity as collision risk, remove catalog
            # records that are demonstrably co-located and co-moving with the
            # target from the same physical association. This is deliberately
            # physics-based rather than name-based.
            if target_norad is not None and norad != target_norad and is_co_located_association(
                target_sat, debris_sat, self.ts
            ):
                associated_objects.append({"name": name, "norad_id": norad})
                continue

            conj = self.compute_conjunction_for_satellites(
                target_sat, target_name, target_norad,
                debris_sat, name, norad,
                search_duration_days, sample_interval_minutes,
            )
            if conj is not None:
                conjunctions.append(conj.to_dict())

        if not conjunctions:
            empty = pd.DataFrame(columns=[
                "object_1_name", "object_1_norad", "object_2_name", "object_2_norad",
                "tca", "mad_km", "object_1_altitude_km", "object_2_altitude_km",
                "object_1_velocity_kms", "object_2_velocity_kms", "risk_level",
            ])
            return (empty, associated_objects) if return_associated else empty

        df = pd.DataFrame(conjunctions).sort_values("mad_km").head(top_n).reset_index(drop=True)
        return (df, associated_objects) if return_associated else df

    # ------------------------------------------------------------------
    # High-level workflows
    # ------------------------------------------------------------------

    def evaluate_real_satellite_path(
        self,
        tle_line1: str,
        tle_line2: str,
        sat_name: str,
        norad_id: int,
        debris_catalog_list: Optional[List[Dict]] = None,
        search_duration_days: float = 7.0,
        auto_fetch_debris: bool = True,
        perigee_km: Optional[float] = None,
        apogee_km: Optional[float] = None,
        inclination_deg: Optional[float] = None,
    ) -> Dict:
        """
        WORKFLOW 1 core: evaluate conjunction risk for a REAL, live
        satellite given its actual TLE. If debris_catalog_list is not
        supplied and auto_fetch_debris is True, a real debris catalog is
        fetched automatically (needs perigee/apogee/inclination, which
        the caller -- orbital_path_simulator.py -- already has from
        live_tracking.derive_orbital_params).
        """
        try:
            target_sat = EarthSatellite(tle_line1, tle_line2, sat_name, self.ts)
        except Exception as e:
            return {"error": f"Could not parse target TLE: {e}"}

        if debris_catalog_list is None:
            if auto_fetch_debris:
                if perigee_km is None or apogee_km is None or inclination_deg is None:
                    return {"error": (
                        "auto_fetch_debris=True requires perigee_km/apogee_km/"
                        "inclination_deg to know what orbital band to search."
                    )}
                try:
                    debris_catalog_list = self.query_debris_in_orbital_band(
                        perigee_km, apogee_km, inclination_deg,
                        exclude_norad_id=norad_id,
                    )
                except Exception as e:
                    return {"error": f"Debris catalog fetch failed: {e}"}
            else:
                debris_catalog_list = []

        if not debris_catalog_list:
            return {
                "total_debris_checked": 0,
                "conjunctions": pd.DataFrame(),
                "risk_summary": "NO_DATA",
                "critical_count": 0,
                "high_count": 0,
                "moderate_count": 0,
            }

        # compute_debris_conjunctions also exposes the association filter so
        # callers using that low-level API still get the same protection.
        conjunctions_df, associated_objects = self.compute_debris_conjunctions(
            target_sat, sat_name, norad_id, debris_catalog_list,
            search_duration_days=search_duration_days,
            return_associated=True,
        )

        risk_counts = (
            conjunctions_df["risk_level"].value_counts().to_dict()
            if not conjunctions_df.empty else {}
        )
        critical = risk_counts.get("CRITICAL", 0)
        high = risk_counts.get("HIGH", 0)
        moderate = risk_counts.get("MODERATE", 0)

        if critical > 0:
            risk_summary = "RISK"
        elif high > 2:
            risk_summary = "CAUTION"
        else:
            risk_summary = "SAFE"

        return {
            "total_debris_checked": len(debris_catalog_list),
            "conjunctions": conjunctions_df,
            "risk_summary": risk_summary,
            "critical_count": critical,
            "high_count": high,
            "moderate_count": moderate,
            "associated_object_count": len(associated_objects),
            "associated_objects": associated_objects,
            "objects_screened": max(0, len(debris_catalog_list) - len(associated_objects)),
        }

    def evaluate_hypothetical_path(
        self,
        perigee_km: float,
        apogee_km: float,
        inclination_deg: float,
        debris_catalog_list: Optional[List[Dict]] = None,
        search_duration_days: float = 7.0,
        auto_fetch_debris: bool = True,
    ) -> Dict:
        """
        WORKFLOW 2: Evaluate a hypothetical orbital path for safety.

        Builds a real, propagatable satellite from the candidate orbital
        parameters via sgp4init (build_hypothetical_satellite -- see that
        function's docstring for why this replaced the old hand-built TLE
        string), then screens it against a real debris catalog.

        Returns a dict with keys:
          - orbital_params: input parameters
          - total_debris_checked: count of debris objects
          - conjunctions: DataFrame of close approaches
          - risk_summary: classification (SAFE, CAUTION, RISK, NO_DATA)
          - critical_count / high_count / moderate_count
        """
        try:
            candidate_sat = build_hypothetical_satellite(
                perigee_km, apogee_km, inclination_deg, self.ts,
            )
        except ValueError as e:
            return {"error": str(e)}

        if debris_catalog_list is None:
            if auto_fetch_debris:
                try:
                    debris_catalog_list = self.query_debris_in_orbital_band(
                        perigee_km, apogee_km, inclination_deg,
                    )
                except Exception as e:
                    return {"error": f"Debris catalog fetch failed: {e}"}
            else:
                debris_catalog_list = []

        if not debris_catalog_list:
            return {
                "orbital_params": {
                    "perigee_km": perigee_km, "apogee_km": apogee_km,
                    "inclination_deg": inclination_deg,
                },
                "total_debris_checked": 0,
                "conjunctions": pd.DataFrame(),
                "risk_summary": "NO_DATA",
                "critical_count": 0,
                "high_count": 0,
                "moderate_count": 0,
            }

        conjunctions_df = self.compute_debris_conjunctions(
            candidate_sat, "HYPOTHETICAL_SAT", None, debris_catalog_list,
            search_duration_days=search_duration_days,
        )

        risk_counts = (
            conjunctions_df["risk_level"].value_counts().to_dict()
            if not conjunctions_df.empty else {}
        )
        critical = risk_counts.get("CRITICAL", 0)
        high = risk_counts.get("HIGH", 0)
        moderate = risk_counts.get("MODERATE", 0)

        if critical > 0:
            risk_summary = "RISK"
        elif high > 2:
            risk_summary = "CAUTION"
        else:
            risk_summary = "SAFE"

        return {
            "orbital_params": {
                "perigee_km": perigee_km,
                "apogee_km": apogee_km,
                "inclination_deg": inclination_deg,
            },
            "total_debris_checked": len(debris_catalog_list),
            "conjunctions": conjunctions_df,
            "risk_summary": risk_summary,
            "critical_count": critical,
            "high_count": high,
            "moderate_count": moderate,
        }


if __name__ == "__main__":
    print("OrbitScreen Path Analysis Module")
    print("=" * 60)
    print("This module is imported by orbital_path_simulator.py.")
    print("See that file for example usage, or run:")
    print("  python -m src.path.orbital_path_simulator")
