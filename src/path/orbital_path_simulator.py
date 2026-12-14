"""
orbital_path_simulator.py — OrbitScreen Path Evaluation Orchestrator

High-level entry point tying together three previously-separate pieces:
  1. Live tracking (src/live/live_tracking.py)          -> real current TLE
  2. Lifetime prediction (src/live/predict_live.py)      -> real ML prediction
  3. Conjunction analysis (src/path/orbital_path_analyzer.py) -> real debris screening

Two workflows:

  WORKFLOW 1 — analyze_active_satellite(norad_id)
    For a REAL satellite already in orbit. Fetches its live TLE, predicts
    remaining lifetime (via the same trained model predict_live.py uses --
    not a second copy of the logic), and screens it against a real,
    auto-fetched debris catalog in its orbital band.

  WORKFLOW 2 — analyze_hypothetical_path(perigee_km, apogee_km, inclination_deg)
    For a PROPOSED orbit that doesn't exist yet. Builds a real propagatable
    satellite from the requested elements (via orbital_path_analyzer's
    sgp4init-based builder) and screens it against the same kind of real
    debris catalog. No lifetime prediction here -- there's no launch date
    or object_type for a satellite that doesn't exist yet, so that number
    would be fabricated. This workflow answers "is this path clear of
    debris", not "how long would it last".

FIXED BUGS (previous version):
  - _predict_lifetime() was a stub that returned {"status": "NOT_YET_IMPLEMENTED"}
    for every call. Lifetime prediction never actually ran as part of path
    evaluation, despite predict_live.py already containing a working,
    tested implementation. This version calls that implementation directly
    (via predict_lifetime_from_state, reusing the already-loaded model).
  - analyze_active_satellite() built its conjunction check using
    state.get("tle_line1", "") / state.get("tle_line2", "") -- keys that
    get_live_orbital_state() never actually populated, so every
    "operational" conjunction analysis silently ran on two empty strings.
    live_tracking.py now returns tle_line1/tle_line2, and this file uses
    the actual fetched TLE.
  - _compute_status() read lifetime.get("remaining_days", ...) but the
    real prediction dict uses the key "predicted_remaining_lifetime_days".
    The mismatch meant status computation always fell back to the
    "no data" branch. Fixed to use the real key.
  - No debris catalog was ever fetched automatically; both workflows
    required the caller to hand-supply one, which nobody was doing. Both
    workflows now auto-fetch a real debris catalog by default.
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

import pandas as pd

from src.live.live_tracking import (
    fetch_live_tle,
    derive_orbital_params,
    fetch_satcat_metadata,
)
from src.live.predict_live import predict_lifetime_from_state, is_actively_maintained
from src.path.orbital_path_analyzer import OrbitalPathAnalyzer


class OrbitScreenIntegration:
    """
    Orchestrates live tracking + lifetime prediction + conjunction
    analysis into the two end-to-end workflows described in the module
    docstring. Lifetime prediction is delegated to the shared lazy ensemble loader in
    src.lifetime.predict_ensemble.
    """

    def __init__(self):
        self.analyzer = OrbitalPathAnalyzer()

    # ------------------------------------------------------------------
    # WORKFLOW 1: real, currently-orbiting satellite
    # ------------------------------------------------------------------

    def analyze_active_satellite(
        self,
        norad_id: int,
        search_duration_days: float = 7.0,
        auto_fetch_debris: bool = True,
        debris_catalog_list: Optional[List[Dict]] = None,
        max_debris_results: int = 50,
    ) -> Dict:
        """
        WORKFLOW 1: Full analysis of a real, currently-tracked satellite.

        Steps:
          1. Fetch its real, live TLE (not derived params only -- the
             actual TLE lines, needed for conjunction propagation).
          2. Fetch SATCAT metadata (launch date, object type, status).
          3. Predict remaining lifetime using the trained model, UNLESS
             the object is actively maintained (ISS-style guard), in
             which case lifetime prediction is skipped and flagged.
          4. Screen against a real debris catalog in the same orbital
             band (auto-fetched from KeepTrack unless the caller
             supplies debris_catalog_list or disables auto-fetch).

        Returns a dict with keys: norad_id, object_name, object_type,
        orbital_state, lifetime (or None), conjunction_analysis, status.
        On any hard failure (e.g. NORAD ID not found), returns a dict
        with an "error" key instead of raising -- this is meant to be
        called from a UI layer that needs to show a message, not a
        traceback.
        """
        try:
            name, tle_line1, tle_line2 = fetch_live_tle(norad_id)
        except Exception as e:
            return {"error": f"Could not fetch live TLE for NORAD {norad_id}: {e}"}

        orbital_state = derive_orbital_params(tle_line1, tle_line2)
        orbital_state["object_name"] = name
        orbital_state["norad_id"] = norad_id
        orbital_state["tle_line1"] = tle_line1
        orbital_state["tle_line2"] = tle_line2

        try:
            satcat = fetch_satcat_metadata(norad_id)
        except Exception as e:
            satcat = {}
            warnings.warn(f"Could not fetch SATCAT metadata for NORAD {norad_id}: {e}")

        # --- Lifetime prediction (real, not a stub) ---
        lifetime = None
        if satcat:
            try:
                lifetime = predict_lifetime_from_state(
                    None, orbital_state, satcat, norad_id
                )
            except ValueError as e:
                # e.g. no launch date on record -- can't predict, but this
                # isn't a fatal error for the whole report
                lifetime = {"prediction_applicable": False, "reason": str(e)}
        else:
            lifetime = {
                "prediction_applicable": False,
                "reason": "SATCAT metadata unavailable; cannot determine launch date or object type.",
            }

        # --- Conjunction / debris analysis (real, auto-fetched) ---
        conjunction_report = self.analyzer.evaluate_real_satellite_path(
            tle_line1, tle_line2, name, norad_id,
            debris_catalog_list=debris_catalog_list,
            search_duration_days=search_duration_days,
            auto_fetch_debris=auto_fetch_debris,
            perigee_km=orbital_state["perigee_km"],
            apogee_km=orbital_state["apogee_km"],
            inclination_deg=orbital_state["inclination_deg"],
        )
        if conjunction_report.get("conjunctions") is not None and max_debris_results:
            conjunction_report["conjunctions"] = conjunction_report["conjunctions"].head(max_debris_results)

        report = {
            "norad_id": norad_id,
            "object_name": name,
            "object_type": satcat.get("OBJECT_TYPE", "UNK") if satcat else "UNK",
            "orbital_state": orbital_state,
            "lifetime": lifetime,
            "conjunction_analysis": conjunction_report,
        }
        report["status"] = self._compute_status(report)
        report["recommendations"] = self._generate_recommendations(report)
        return report

    # ------------------------------------------------------------------
    # WORKFLOW 2: hypothetical / proposed orbit
    # ------------------------------------------------------------------

    def analyze_hypothetical_path(
        self,
        perigee_km: float,
        apogee_km: float,
        inclination_deg: float,
        search_duration_days: float = 7.0,
        auto_fetch_debris: bool = True,
        debris_catalog_list: Optional[List[Dict]] = None,
        max_debris_results: int = 50,
    ) -> Dict:
        """
        WORKFLOW 2: Evaluate a proposed (not-yet-launched) orbit for
        debris safety. No lifetime prediction -- a hypothetical satellite
        has no launch date or object type, so a "predicted lifetime"
        number here would be fabricated, not modeled. This workflow only
        answers the debris-proximity question.
        """
        result = self.analyzer.evaluate_hypothetical_path(
            perigee_km, apogee_km, inclination_deg,
            debris_catalog_list=debris_catalog_list,
            search_duration_days=search_duration_days,
            auto_fetch_debris=auto_fetch_debris,
        )

        if "error" in result:
            return result

        if result.get("conjunctions") is not None and max_debris_results:
            result["conjunctions"] = result["conjunctions"].head(max_debris_results)

        result["recommendations"] = self._recommend_hypothetical_path(result)
        return result

    # ------------------------------------------------------------------
    # Status / recommendation helpers
    # ------------------------------------------------------------------

    def _compute_status(self, report: Dict) -> str:
        """
        Overall status for a real-satellite report. FIXED: previously
        read lifetime.get("remaining_days", ...) which never existed on
        the real prediction dict (the actual key is
        predicted_remaining_lifetime_days) -- so this always fell
        through to a default. Now reads the correct key, and also
        accounts for the "actively maintained" and "no data" cases.
        """
        lifetime = report.get("lifetime") or {}
        conjunction = report.get("conjunction_analysis") or {}

        risk_summary = conjunction.get("risk_summary", "NO_DATA")
        critical_count = conjunction.get("critical_count", 0)

        if critical_count > 0:
            return "CRITICAL"

        if lifetime.get("prediction_applicable") is False:
            # Actively maintained or no data -- debris risk is still what matters
            if risk_summary == "RISK":
                return "RISK"
            elif risk_summary == "CAUTION":
                return "CAUTION"
            else:
                return "NOMINAL"

        remaining = lifetime.get("predicted_remaining_lifetime_days")
        if remaining is not None and remaining < 30:
            return "CRITICAL"
        elif remaining is not None and remaining < 180:
            return "CAUTION"
        elif risk_summary == "RISK":
            return "RISK"
        elif risk_summary == "CAUTION":
            return "CAUTION"
        else:
            return "NOMINAL"

    def _generate_recommendations(self, report: Dict) -> List[str]:
        """Plain-language recommendations for a real-satellite report."""
        recs = []
        lifetime = report.get("lifetime") or {}
        conjunction = report.get("conjunction_analysis") or {}

        if lifetime.get("prediction_applicable") is False:
            recs.append(lifetime.get("reason", "Lifetime prediction not applicable to this object."))
        else:
            remaining = lifetime.get("predicted_remaining_lifetime_days")
            if remaining is not None:
                if remaining < 30:
                    recs.append(
                        f"Object predicted to decay within {remaining:.0f} days. "
                        "Treat lifetime estimate as imminent-reentry, not long-term."
                    )
                elif remaining < 180:
                    recs.append(
                        f"Object predicted to decay within ~{remaining:.0f} days "
                        f"({remaining/30:.1f} months). Monitor periodically."
                    )

        critical = conjunction.get("critical_count", 0)
        high = conjunction.get("high_count", 0)
        if critical > 0:
            recs.append(
                f"{critical} conjunction(s) found within {2}km (CRITICAL threshold) "
                "over the search window. Verify against operator conjunction data "
                "before treating this as actionable -- this is geometric screening, "
                "not a calibrated collision probability."
            )
        elif high > 0:
            recs.append(
                f"{high} conjunction(s) found within 10km (HIGH threshold) over the "
                "search window. Worth monitoring."
            )

        if conjunction.get("risk_summary") == "NO_DATA":
            recs.append(
                "No debris catalog data was available for this orbital band "
                "(fetch may have failed or found no nearby real objects). "
                "Conjunction analysis is incomplete."
            )

        if not recs:
            recs.append("No elevated risks identified in the current analysis window.")

        return recs

    def _recommend_hypothetical_path(self, result: Dict) -> List[str]:
        """Plain-language recommendations for a hypothetical-path report."""
        recs = []
        risk_summary = result.get("risk_summary", "NO_DATA")
        critical = result.get("critical_count", 0)
        high = result.get("high_count", 0)
        checked = result.get("total_debris_checked", 0)

        if risk_summary == "NO_DATA":
            recs.append(
                "No real tracked objects were found in a similar orbital band, or "
                "the debris catalog fetch failed. This does not mean the orbit is "
                "safe -- it means no comparison data was available."
            )
        elif critical > 0:
            recs.append(
                f"{critical} real tracked object(s) come within 2km of this candidate "
                f"path over the search window (out of {checked} objects screened). "
                "This is proximity SCREENING against real objects, not a collision "
                "probability -- treat as a strong signal to reconsider this orbital "
                "band, not as a computed risk percentage."
            )
        elif high > 0:
            recs.append(
                f"{high} real tracked object(s) come within 10km of this candidate "
                f"path (out of {checked} objects screened). Consider a wider "
                "altitude/inclination offset from the busiest bands if avoidable."
            )
        else:
            recs.append(
                f"No close approaches found within {checked} real tracked objects "
                "screened in this orbital band over the search window."
            )

        return recs


def main():
    """
    Demonstrates both workflows end-to-end. Requires internet access to
    api.keeptrack.space (plus a valid KEEPTRACK_API_KEY); if run in a
    restricted sandbox both calls will report
    a fetch failure rather than crash -- that's expected there.
    """
    integration = OrbitScreenIntegration()

    print("=" * 70)
    print("WORKFLOW 1: Real satellite (ISS, NORAD 25544)")
    print("=" * 70)
    report = integration.analyze_active_satellite(25544)
    if "error" in report:
        print(f"Failed: {report['error']}")
    else:
        print(f"Object: {report['object_name']} ({report['object_type']})")
        print(f"Status: {report['status']}")
        lt = report["lifetime"]
        if lt.get("prediction_applicable") is False:
            print(f"Lifetime: N/A -- {lt.get('reason')}")
        else:
            print(f"Lifetime remaining: {lt.get('predicted_remaining_lifetime_days')} days")
        conj = report["conjunction_analysis"]
        print(f"Debris checked: {conj.get('total_debris_checked', 0)}")
        print(f"Risk summary: {conj.get('risk_summary')}")
        for rec in report["recommendations"]:
            print(f"  - {rec}")

    print()
    print("=" * 70)
    print("WORKFLOW 2: Hypothetical orbit (500km circular, 97.5deg SSO)")
    print("=" * 70)
    result = integration.analyze_hypothetical_path(
        perigee_km=500, apogee_km=500, inclination_deg=97.5
    )
    if "error" in result:
        print(f"Failed: {result['error']}")
    else:
        print(f"Risk summary: {result.get('risk_summary')}")
        print(f"Debris checked: {result.get('total_debris_checked', 0)}")
        conjunctions = result.get("conjunctions")
        if conjunctions is not None and not conjunctions.empty:
            print("Closest approaches:")
            print(conjunctions[["object_2_name", "mad_km", "risk_level"]].to_string(index=False))
        for rec in result["recommendations"]:
            print(f"  - {rec}")


if __name__ == "__main__":
    main()
