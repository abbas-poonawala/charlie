"""
tests/test_path_evaluation.py — Tests for the path evaluation system.

Runs with NO network access required: real TLE strings are hardcoded
(genuine historical TLE data, used here purely for orbital-mechanics
correctness, not live tracking), and every function that would otherwise
hit api.keeptrack.space (debris_catalog.fetch_group_tles, live_tracking.fetch_live_tle,
live_tracking.fetch_satcat_metadata) is monkeypatched.

Run with:
    cd charlie && python -m pytest tests/test_path_evaluation.py -v
"""

import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from skyfield.api import load

from src.path.orbital_path_analyzer import (
    OrbitalPathAnalyzer,
    build_hypothetical_satellite,
)
from src.path import debris_catalog
from src.path.orbital_path_simulator import OrbitScreenIntegration

# ---------------------------------------------------------------------------
# Real, historical TLE data (public data; used for orbital-mechanics
# correctness testing only -- not live-fetched, no network needed).
# ---------------------------------------------------------------------------

ISS_NAME = "ISS (ZARYA)"
ISS_L1 = "1 25544U 98067A   19343.69339541  .00001764  00000-0  38792-4 0  9991"
ISS_L2 = "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482"

NOAA14_NAME = "NOAA 14"
NOAA14_L1 = "1 23455U 94089A   19343.53812477  .00000076  00000-0  70256-4 0  9995"
NOAA14_L2 = "2 23455  99.0316 145.4267 0011234  76.0410 284.2359 14.11711747335933"

# A satellite deliberately given the same elements as ISS (min distance ~ 0)
ISS_CLONE_L1 = "1 90001U 98067A   19343.69339541  .00001764  00000-0  38792-4 0  9992"
ISS_CLONE_L2 = "2 90001  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202480"


# ---------------------------------------------------------------------------
# build_hypothetical_satellite
# ---------------------------------------------------------------------------

class TestBuildHypotheticalSatellite:
    def setup_method(self):
        self.ts = load.timescale()

    def test_produces_finite_position(self):
        sat = build_hypothetical_satellite(400, 420, 51.6, self.ts)
        pos = sat.at(self.ts.now()).position.km
        assert np.all(np.isfinite(pos))

    def test_altitude_is_actually_respected(self):
        """The bug this replaced silently ignored the requested altitude.
        Verify the built satellite's altitude is actually close to what
        was requested, not some arbitrary/default value."""
        sat = build_hypothetical_satellite(500, 500, 0.0, self.ts)  # circular equatorial
        pos = sat.at(self.ts.now()).position.km
        earth_radius_km = 6378.135
        altitude = np.linalg.norm(pos) - earth_radius_km
        assert abs(altitude - 500) < 5  # within 5km of requested circular altitude

    def test_inclination_is_respected(self):
        sat = build_hypothetical_satellite(500, 500, 97.5, self.ts, name="SSO_TEST")
        # inclination should show up in the underlying satrec
        assert abs(np.degrees(sat.model.inclo) - 97.5) < 0.01

    def test_rejects_apogee_less_than_perigee(self):
        with pytest.raises(ValueError, match="apogee_km"):
            build_hypothetical_satellite(500, 400, 51.6, self.ts)

    def test_rejects_invalid_inclination(self):
        with pytest.raises(ValueError, match="inclination_deg"):
            build_hypothetical_satellite(400, 420, 250.0, self.ts)

    def test_rejects_perigee_below_earth_center(self):
        with pytest.raises(ValueError, match="perigee_km"):
            build_hypothetical_satellite(-7000, -6000, 51.6, self.ts)

    def test_different_calls_get_distinct_names(self):
        s1 = build_hypothetical_satellite(400, 420, 51.6, self.ts, name="A")
        s2 = build_hypothetical_satellite(600, 620, 97.0, self.ts, name="B")
        assert s1.name == "A"
        assert s2.name == "B"


# ---------------------------------------------------------------------------
# Conjunction engine (real TLEs, no network)
# ---------------------------------------------------------------------------

class TestConjunctionEngine:
    def setup_method(self):
        self.analyzer = OrbitalPathAnalyzer()

    def test_real_tle_conjunction_runs_and_returns_finite_distance(self):
        conj = self.analyzer.compute_conjunction(
            ISS_L1, ISS_L2, ISS_NAME,
            NOAA14_L1, NOAA14_L2, NOAA14_NAME,
            search_duration_days=1.0,
            sample_interval_minutes=5.0,
        )
        assert conj is not None
        assert np.isfinite(conj.mad_km)
        assert conj.mad_km > 0
        assert conj.object_1_norad == 25544
        assert conj.object_2_norad == 23455

    def test_identical_orbits_produce_near_zero_distance(self):
        """Two satellites on (near-)identical orbital elements at the same
        epoch should have a minimum approach distance very close to zero
        -- a sanity check that the propagation math is actually computing
        real geometric distance, not something degenerate."""
        conj = self.analyzer.compute_conjunction(
            ISS_L1, ISS_L2, ISS_NAME,
            ISS_CLONE_L1, ISS_CLONE_L2, "ISS_CLONE",
            search_duration_days=0.1,
            sample_interval_minutes=1.0,
        )
        assert conj is not None
        assert conj.mad_km < 5.0  # essentially co-located

    def test_risk_level_classification(self):
        conj = self.analyzer.compute_conjunction(
            ISS_L1, ISS_L2, ISS_NAME,
            ISS_CLONE_L1, ISS_CLONE_L2, "ISS_CLONE",
            search_duration_days=0.1,
            sample_interval_minutes=1.0,
        )
        assert conj.risk_level in {"CRITICAL", "HIGH", "MODERATE"}
        if conj.mad_km < 2:
            assert conj.risk_level == "CRITICAL"

    def test_malformed_tle_returns_none_not_exception(self):
        conj = self.analyzer.compute_conjunction(
            "garbage", "garbage", "BAD",
            ISS_L1, ISS_L2, ISS_NAME,
        )
        assert conj is None

    def test_compute_debris_conjunctions_ranks_by_distance(self):
        ts = load.timescale()
        target = build_hypothetical_satellite(408, 410, 51.6, ts, name="TARGET")
        debris_list = [
            {"name": ISS_NAME, "tle_line1": ISS_L1, "tle_line2": ISS_L2, "norad_id": 25544},
            {"name": NOAA14_NAME, "tle_line1": NOAA14_L1, "tle_line2": NOAA14_L2, "norad_id": 23455},
        ]
        df = self.analyzer.compute_debris_conjunctions(
            target, "TARGET", None, debris_list,
            search_duration_days=0.5, sample_interval_minutes=5.0,
        )
        assert isinstance(df, pd.DataFrame)
        if len(df) > 1:
            assert df["mad_km"].is_monotonic_increasing

    def test_compute_debris_conjunctions_skips_malformed_entries_without_crashing(self):
        ts = load.timescale()
        target = build_hypothetical_satellite(408, 410, 51.6, ts, name="TARGET")
        debris_list = [
            {"name": "BROKEN", "tle_line1": "", "tle_line2": "", "norad_id": 1},
            {"name": ISS_NAME, "tle_line1": ISS_L1, "tle_line2": ISS_L2, "norad_id": 25544},
        ]
        df = self.analyzer.compute_debris_conjunctions(target, "TARGET", None, debris_list)
        assert len(df) == 1  # broken entry skipped, good one kept

    def test_empty_debris_list_returns_empty_dataframe_not_error(self):
        ts = load.timescale()
        target = build_hypothetical_satellite(408, 410, 51.6, ts, name="TARGET")
        df = self.analyzer.compute_debris_conjunctions(target, "TARGET", None, [])
        assert isinstance(df, pd.DataFrame)
        assert df.empty


# ---------------------------------------------------------------------------
# debris_catalog filtering logic (no network -- constructed TLE tuples)
# ---------------------------------------------------------------------------

class TestDebrisCatalogFiltering:
    def test_filter_by_orbital_regime_keeps_matching_and_drops_distant(self):
        objects = [
            (ISS_NAME, ISS_L1, ISS_L2),        # ~410km, 51.6 deg
            (NOAA14_NAME, NOAA14_L1, NOAA14_L2),  # ~850km, 99 deg -- different regime
        ]
        filtered = debris_catalog.filter_by_orbital_regime(
            objects, perigee_km=400, apogee_km=420, inclination_deg=51.6,
            altitude_tolerance_km=100, inclination_tolerance_deg=10,
        )
        names = [f[0] for f in filtered]
        assert ISS_NAME in names
        assert NOAA14_NAME not in names

    def test_filter_skips_unparsable_tle_without_crashing(self):
        objects = [("BAD", "garbage1", "garbage2"), (ISS_NAME, ISS_L1, ISS_L2)]
        filtered = debris_catalog.filter_by_orbital_regime(
            objects, perigee_km=400, apogee_km=420, inclination_deg=51.6,
        )
        assert len(filtered) == 1
        assert filtered[0][0] == ISS_NAME

    def test_to_debris_dicts_extracts_norad_id(self):
        objects = [(ISS_NAME, ISS_L1, ISS_L2)]
        dicts = debris_catalog.to_debris_dicts(objects)
        assert dicts[0]["norad_id"] == 25544
        assert dicts[0]["tle_line1"] == ISS_L1

    def test_get_debris_catalog_excludes_self(self, monkeypatch):
        def fake_fetch_catalog(groups=None):
            return [(ISS_NAME, ISS_L1, ISS_L2), (NOAA14_NAME, NOAA14_L1, NOAA14_L2)]

        monkeypatch.setattr(debris_catalog, "fetch_catalog", fake_fetch_catalog)
        catalog = debris_catalog.get_debris_catalog(
            perigee_km=400, apogee_km=420, inclination_deg=51.6,
            exclude_norad_id=25544,
        )
        norad_ids = [d["norad_id"] for d in catalog]
        assert 25544 not in norad_ids

    def test_fetch_catalog_raises_if_all_groups_fail(self, monkeypatch):
        def fake_fetch_group_tles(group, timeout=20):
            raise ConnectionError("simulated network failure")

        monkeypatch.setattr(debris_catalog, "fetch_group_tles", fake_fetch_group_tles)
        debris_catalog.clear_cache()
        with pytest.raises(RuntimeError, match="Failed to fetch ANY debris group"):
            debris_catalog.fetch_catalog(groups=["active", "cosmos-1408-debris"])


# ---------------------------------------------------------------------------
# Orchestrator (OrbitScreenIntegration) -- edge cases, all network mocked
# ---------------------------------------------------------------------------

class TestOrbitScreenIntegrationRealSatellite:
    def setup_method(self):
        self.integration = OrbitScreenIntegration()

    def test_invalid_norad_id_returns_error_not_exception(self, monkeypatch):
        import src.path.orbital_path_simulator as sim_mod

        def fake_fetch_live_tle(norad_id):
            raise ValueError(f"No TLE data returned for NORAD ID {norad_id}.")

        monkeypatch.setattr(sim_mod, "fetch_live_tle", fake_fetch_live_tle)
        report = self.integration.analyze_active_satellite(999999999)
        assert "error" in report

    def test_active_satellite_guard_skips_lifetime_but_still_screens_debris(self, monkeypatch):
        import src.path.orbital_path_simulator as sim_mod

        def fake_fetch_live_tle(norad_id):
            return ISS_NAME, ISS_L1, ISS_L2

        def fake_fetch_satcat_metadata(norad_id):
            return {
                "LAUNCH_DATE": "1998-11-20",
                "OBJECT_TYPE": "PAYLOAD",
                "RCS": "large",
                "OPS_STATUS_CODE": "+",  # active/operational
            }

        def fake_evaluate_real_satellite_path(*args, **kwargs):
            return {
                "total_debris_checked": 2,
                "conjunctions": pd.DataFrame(),
                "risk_summary": "SAFE",
                "critical_count": 0, "high_count": 0, "moderate_count": 0,
            }

        monkeypatch.setattr(sim_mod, "fetch_live_tle", fake_fetch_live_tle)
        monkeypatch.setattr(sim_mod, "fetch_satcat_metadata", fake_fetch_satcat_metadata)
        monkeypatch.setattr(
            self.integration.analyzer, "evaluate_real_satellite_path",
            fake_evaluate_real_satellite_path,
        )

        report = self.integration.analyze_active_satellite(25544)
        assert "error" not in report
        assert report["lifetime"]["prediction_applicable"] is False
        assert "actively" in report["lifetime"]["reason"].lower()
        # Debris screening must still have run despite the active-status guard
        assert report["conjunction_analysis"]["total_debris_checked"] == 2
        assert report["status"] == "NOMINAL"

    def test_passive_debris_object_gets_real_lifetime_prediction(self, monkeypatch):
        import src.path.orbital_path_simulator as sim_mod

        def fake_fetch_live_tle(norad_id):
            return "OLD DEBRIS", NOAA14_L1, NOAA14_L2

        def fake_fetch_satcat_metadata(norad_id):
            return {
                "LAUNCH_DATE": "1994-01-01",
                "OBJECT_TYPE": "DEBRIS",
                "RCS": "",
                "OPS_STATUS_CODE": "D",  # decayed/inactive
            }

        def fake_evaluate_real_satellite_path(*args, **kwargs):
            return {
                "total_debris_checked": 5,
                "conjunctions": pd.DataFrame(),
                "risk_summary": "SAFE",
                "critical_count": 0, "high_count": 0, "moderate_count": 0,
            }

        monkeypatch.setattr(sim_mod, "fetch_live_tle", fake_fetch_live_tle)
        monkeypatch.setattr(sim_mod, "fetch_satcat_metadata", fake_fetch_satcat_metadata)
        monkeypatch.setattr(
            self.integration.analyzer, "evaluate_real_satellite_path",
            fake_evaluate_real_satellite_path,
        )

        report = self.integration.analyze_active_satellite(23455)
        assert "error" not in report
        # This is the bug-fix assertion: lifetime prediction must have
        # actually run (not "NOT_YET_IMPLEMENTED"), and status must be
        # computed from the correct key.
        assert report["lifetime"]["prediction_applicable"] is True
        assert isinstance(report["lifetime"]["predicted_remaining_lifetime_days"], float)
        assert report["status"] in {"NOMINAL", "CAUTION", "CRITICAL", "RISK"}

    def test_missing_satcat_does_not_crash_report(self, monkeypatch):
        import src.path.orbital_path_simulator as sim_mod

        def fake_fetch_live_tle(norad_id):
            return ISS_NAME, ISS_L1, ISS_L2

        def fake_fetch_satcat_metadata(norad_id):
            raise ConnectionError("simulated SATCAT outage")

        def fake_evaluate_real_satellite_path(*args, **kwargs):
            return {
                "total_debris_checked": 0, "conjunctions": pd.DataFrame(),
                "risk_summary": "NO_DATA", "critical_count": 0, "high_count": 0, "moderate_count": 0,
            }

        monkeypatch.setattr(sim_mod, "fetch_live_tle", fake_fetch_live_tle)
        monkeypatch.setattr(sim_mod, "fetch_satcat_metadata", fake_fetch_satcat_metadata)
        monkeypatch.setattr(
            self.integration.analyzer, "evaluate_real_satellite_path",
            fake_evaluate_real_satellite_path,
        )

        report = self.integration.analyze_active_satellite(25544)
        assert "error" not in report
        assert report["lifetime"]["prediction_applicable"] is False


class TestOrbitScreenIntegrationHypothetical:
    def setup_method(self):
        self.integration = OrbitScreenIntegration()

    def test_hypothetical_path_with_mocked_debris_produces_full_report(self, monkeypatch):
        debris_list = [
            {"name": ISS_NAME, "tle_line1": ISS_L1, "tle_line2": ISS_L2, "norad_id": 25544},
        ]

        def fake_query_debris(*args, **kwargs):
            return debris_list

        monkeypatch.setattr(
            self.integration.analyzer, "query_debris_in_orbital_band", fake_query_debris
        )

        result = self.integration.analyze_hypothetical_path(
            perigee_km=400, apogee_km=420, inclination_deg=51.6,
            search_duration_days=1.0,
        )
        assert "error" not in result
        assert result["total_debris_checked"] == 1
        assert "recommendations" in result
        assert isinstance(result["conjunctions"], pd.DataFrame)

    def test_hypothetical_path_invalid_orbit_returns_error(self):
        result = self.integration.analyze_hypothetical_path(
            perigee_km=500, apogee_km=400, inclination_deg=51.6,  # apogee < perigee
        )
        assert "error" in result

    def test_hypothetical_path_debris_fetch_failure_returns_error_not_exception(self, monkeypatch):
        def fake_query_debris(*args, **kwargs):
            raise RuntimeError("simulated KeepTrack outage")

        monkeypatch.setattr(
            self.integration.analyzer, "query_debris_in_orbital_band", fake_query_debris
        )
        result = self.integration.analyze_hypothetical_path(
            perigee_km=400, apogee_km=420, inclination_deg=51.6,
        )
        assert "error" in result

    def test_hypothetical_path_no_debris_found_returns_no_data_not_crash(self, monkeypatch):
        def fake_query_debris(*args, **kwargs):
            return []

        monkeypatch.setattr(
            self.integration.analyzer, "query_debris_in_orbital_band", fake_query_debris
        )
        result = self.integration.analyze_hypothetical_path(
            perigee_km=400, apogee_km=420, inclination_deg=51.6,
        )
        assert "error" not in result
        assert result["risk_summary"] == "NO_DATA"
        assert result["total_debris_checked"] == 0

    def test_hypothetical_path_disable_auto_fetch_uses_empty_catalog(self):
        result = self.integration.analyze_hypothetical_path(
            perigee_km=400, apogee_km=420, inclination_deg=51.6,
            auto_fetch_debris=False,
        )
        assert "error" not in result
        assert result["risk_summary"] == "NO_DATA"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
