"""
tests/test_fetch_tle_history.py — Tests for fetch_tle_history_from_hf.py

Builds a LOCAL mock parquet file with the exact column schema documented
on https://huggingface.co/datasets/juliensimon/space-track-tle-history
(norad_id, epoch, inclination, raan, eccentricity, arg_perigee,
mean_anomaly, mean_motion, mean_motion_dot, bstar, intl_designator,
altitude_km) and points query_tle_history_for_objects() at it via the
`parquet_files=` injection param, so this test needs NO network access
and does not depend on huggingface.co being reachable.

This proves the SQL query, the orbital-element math, and the
snapshot-to-training-row transform are correct. It does NOT prove the
real 238M-row Hugging Face fetch succeeds -- that requires running
fetch_tle_history_from_hf.py for real on a machine with internet access.

Run with:
    cd charlie && python -m pytest tests/test_fetch_tle_history.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.lifetime.fetch_tle_history_from_hf import (
    build_year_file_list,
    derive_orbital_params_from_elements,
    query_tle_history_for_objects,
    build_multi_snapshot_dataset,
    DATASET_MIN_YEAR,
    DATASET_MAX_YEAR,
)

EARTH_RADIUS_KM = 6378.135


@pytest.fixture
def mock_tle_history_parquet(tmp_path):
    """
    Build a small local parquet file with the real HF dataset's exact
    schema, covering two synthetic objects across a few snapshot epochs
    each. Object 90001 has elements consistent with a real, slowly
    decaying LEO object (perigee shrinking over time); object 90002 is a
    short-lived object with only one snapshot.
    """
    rows = []

    # Object 90001: 5 snapshots, perigee/altitude decaying over time
    # (roughly ISS-like elements: mean_motion ~15.5 rev/day, incl 51.6)
    epochs = pd.date_range("2020-01-01", periods=5, freq="90D", tz="UTC")
    mean_motions = [15.50, 15.52, 15.55, 15.60, 15.70]  # increasing -> orbit shrinking
    for epoch, mm in zip(epochs, mean_motions):
        rows.append({
            "norad_id": 90001,
            "epoch": epoch,
            "inclination": 51.6,
            "raan": 100.0,
            "eccentricity": 0.001,
            "arg_perigee": 45.0,
            "mean_anomaly": 10.0,
            "mean_motion": mm,
            "mean_motion_dot": 0.0001 * (mm - 15.5),  # drag signal increasing
            "bstar": 0.0002,
            "intl_designator": "20001A",
            "altitude_km": 400.0,
        })

    # Object 90002: single snapshot, short-lived rocket body
    rows.append({
        "norad_id": 90002,
        "epoch": pd.Timestamp("2021-06-15", tz="UTC"),
        "inclination": 28.5,
        "raan": 200.0,
        "eccentricity": 0.02,
        "arg_perigee": 90.0,
        "mean_anomaly": 5.0,
        "mean_motion": 15.9,
        "mean_motion_dot": 0.0005,
        "bstar": 0.001,
        "intl_designator": "21030B",
        "altitude_km": 250.0,
    })

    # An object NOT in our target list -- should never appear in query
    # results once we filter by norad_id IN (...).
    rows.append({
        "norad_id": 12345,
        "epoch": pd.Timestamp("2020-06-01", tz="UTC"),
        "inclination": 97.0,
        "raan": 0.0,
        "eccentricity": 0.001,
        "arg_perigee": 0.0,
        "mean_anomaly": 0.0,
        "mean_motion": 14.9,
        "mean_motion_dot": 0.0,
        "bstar": 0.0,
        "intl_designator": "19001A",
        "altitude_km": 700.0,
    })

    df = pd.DataFrame(rows)
    path = tmp_path / "mock_tle_2020.parquet"
    df.to_parquet(path)
    return str(path)


class TestBuildYearFileList:
    def test_generates_correct_range(self):
        files = build_year_file_list(2020, 2022)
        assert len(files) == 3
        assert files[0].endswith("tle_2020.parquet")
        assert files[-1].endswith("tle_2022.parquet")

    def test_clamps_to_dataset_bounds(self):
        files = build_year_file_list(1900, 2100)
        assert files[0].endswith(f"tle_{DATASET_MIN_YEAR}.parquet")
        assert files[-1].endswith(f"tle_{DATASET_MAX_YEAR}.parquet")

    def test_single_year(self):
        files = build_year_file_list(2015, 2015)
        assert len(files) == 1


class TestDeriveOrbitalParamsFromElements:
    def test_leo_circular_orbit_gives_reasonable_altitude(self):
        # ~15.5 rev/day is a typical ISS-band mean motion
        apogee, perigee, period = derive_orbital_params_from_elements(
            inclination_deg=51.6, eccentricity=0.001, mean_motion_rev_per_day=15.5
        )
        assert 300 < perigee < 500
        assert 300 < apogee < 500
        assert 85 < period < 95  # minutes, typical LEO period

    def test_higher_mean_motion_means_lower_altitude(self):
        """Physical sanity check: faster orbits (higher mean motion) are
        lower altitude. This is the exact relationship that matters for
        detecting orbital decay across snapshots."""
        _, perigee_slow, _ = derive_orbital_params_from_elements(51.6, 0.001, 15.0)
        _, perigee_fast, _ = derive_orbital_params_from_elements(51.6, 0.001, 16.0)
        assert perigee_fast < perigee_slow

    def test_eccentricity_widens_apogee_perigee_gap(self):
        apogee_circ, perigee_circ, _ = derive_orbital_params_from_elements(51.6, 0.0001, 15.0)
        apogee_ecc, perigee_ecc, _ = derive_orbital_params_from_elements(51.6, 0.05, 15.0)
        assert (apogee_ecc - perigee_ecc) > (apogee_circ - perigee_circ)


class TestQueryTleHistoryForObjects:
    def test_filters_to_requested_norad_ids_only(self, mock_tle_history_parquet):
        con = duckdb.connect()
        result = query_tle_history_for_objects(
            norad_ids=[90001, 90002],
            min_year=2020, max_year=2020,
            con=con,
            parquet_files=[mock_tle_history_parquet],
        )
        assert set(result["norad_id"].unique()) == {90001, 90002}
        assert 12345 not in result["norad_id"].values

    def test_returns_all_snapshots_for_multi_epoch_object(self, mock_tle_history_parquet):
        con = duckdb.connect()
        result = query_tle_history_for_objects(
            norad_ids=[90001], min_year=2020, max_year=2020,
            con=con, parquet_files=[mock_tle_history_parquet],
        )
        assert len(result) == 5  # all 5 synthetic snapshots for object 90001

    def test_empty_norad_id_list_returns_empty(self, mock_tle_history_parquet):
        con = duckdb.connect()
        result = query_tle_history_for_objects(
            norad_ids=[999999], min_year=2020, max_year=2020,
            con=con, parquet_files=[mock_tle_history_parquet],
        )
        assert result.empty


class TestBuildMultiSnapshotDataset:
    def _target_list(self):
        return pd.DataFrame([
            {
                "norad_id": 90001, "object_name": "MOCK SAT A", "cospar_id": "20001A",
                "object_type": "PAY", "launch_date": pd.Timestamp("2019-01-01", tz="UTC"),
                "decay_date": pd.Timestamp("2020-12-01", tz="UTC"),
                "days_in_orbit": 700, "has_rcs": True,
            },
            {
                "norad_id": 90002, "object_name": "MOCK SAT B", "cospar_id": "21030B",
                "object_type": "R/B", "launch_date": pd.Timestamp("2021-06-01", tz="UTC"),
                "decay_date": pd.Timestamp("2021-07-01", tz="UTC"),
                "days_in_orbit": 30, "has_rcs": False,
            },
        ])

    def test_produces_one_row_per_valid_snapshot(self, mock_tle_history_parquet):
        con = duckdb.connect()
        tle_history = query_tle_history_for_objects(
            [90001, 90002], 2020, 2021, con=con,
            parquet_files=[mock_tle_history_parquet],
        )
        result = build_multi_snapshot_dataset(self._target_list(), tle_history)
        # object 90001 has 5 synthetic snapshots (2020-01-01 .. 2020-12-26 at
        # 90-day steps) but its mock decay_date is 2020-12-01 -- so the 5th
        # snapshot (2020-12-26) is AFTER decay and must be correctly excluded,
        # leaving 4. This is the post-decay filter working as intended, not
        # a bug: verifies the code doesn't emit negative-lifetime rows.
        assert (result["norad_id"] == 90001).sum() == 4
        # object 90002 has 1 snapshot (2021-06-15), before its 2021-07-01 decay
        assert (result["norad_id"] == 90002).sum() == 1

    def test_remaining_lifetime_days_is_exact_and_decreasing(self, mock_tle_history_parquet):
        con = duckdb.connect()
        tle_history = query_tle_history_for_objects(
            [90001], 2020, 2021, con=con, parquet_files=[mock_tle_history_parquet],
        )
        result = build_multi_snapshot_dataset(self._target_list(), tle_history)
        result = result.sort_values("snapshot_epoch")
        # remaining_lifetime_days must strictly decrease as snapshot_epoch advances
        diffs = result["remaining_lifetime_days"].diff().dropna()
        assert (diffs < 0).all()

    def test_perigee_shrinks_as_drag_increases(self, mock_tle_history_parquet):
        """The mock data was built with mean_motion increasing over time
        (simulating real drag-induced decay). Confirm the derived
        perigee actually reflects that -- i.e. the feature engineering
        captures a real decaying trajectory, not just noise."""
        con = duckdb.connect()
        tle_history = query_tle_history_for_objects(
            [90001], 2020, 2021, con=con, parquet_files=[mock_tle_history_parquet],
        )
        result = build_multi_snapshot_dataset(self._target_list(), tle_history).sort_values("snapshot_epoch")
        perigees = result["perigee_km"].values
        assert perigees[-1] < perigees[0]  # perigee dropped over the snapshot series

    def test_drag_features_carried_through(self, mock_tle_history_parquet):
        con = duckdb.connect()
        tle_history = query_tle_history_for_objects(
            [90001], 2020, 2021, con=con, parquet_files=[mock_tle_history_parquet],
        )
        result = build_multi_snapshot_dataset(self._target_list(), tle_history)
        assert "early_bstar" in result.columns
        assert "early_mean_motion_dot" in result.columns
        assert result["early_bstar"].notna().all()

    def test_object_missing_from_target_list_is_skipped_not_crashed(self, mock_tle_history_parquet):
        con = duckdb.connect()
        tle_history = query_tle_history_for_objects(
            [90001, 12345], 2020, 2021, con=con,
            parquet_files=[mock_tle_history_parquet],
        )
        # 12345 has no entry in target_list -- must be silently skipped,
        # not raise a KeyError
        result = build_multi_snapshot_dataset(self._target_list(), tle_history)
        assert 12345 not in result["norad_id"].values

    def test_snapshots_after_decay_date_are_excluded(self):
        """Sanity/edge-case: a snapshot epoch after the recorded decay
        date should never produce a negative remaining_lifetime_days row."""
        tle_history = pd.DataFrame([{
            "norad_id": 90001, "epoch": pd.Timestamp("2021-01-01", tz="UTC"),
            "inclination": 51.6, "eccentricity": 0.001, "mean_motion": 15.5,
            "mean_motion_dot": 0.0, "bstar": 0.0,
        }])
        result = build_multi_snapshot_dataset(self._target_list(), tle_history)
        assert result.empty  # 2021-01-01 is after object 90001's 2020-12-01 decay


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
