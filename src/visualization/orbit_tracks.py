"""Generate display data from real TLEs or validated hypothetical SGP4 states.

This module deliberately contains no UI code: Streamlit consumes the returned
dataframes, while Skyfield remains the sole source of propagated states.
"""
from datetime import timedelta
import numpy as np
import pandas as pd
from skyfield.api import EarthSatellite, load


def propagate_ground_track(line1, line2, name, hours=6, points=240):
    """Return an actual SGP4-propagated ground track for a TLE."""
    ts = load.timescale()
    satellite = EarthSatellite(line1, line2, name, ts)
    now = ts.now()
    offsets = np.linspace(0, hours / 24, points)
    times = ts.tt_jd(now.tt + offsets)
    subpoints = satellite.at(times).subpoint()
    velocity = satellite.at(times).velocity.km_per_s
    return pd.DataFrame({
        "time": pd.to_datetime(times.utc_iso(), utc=True),
        "latitude": subpoints.latitude.degrees,
        "longitude": subpoints.longitude.degrees,
        "altitude_km": subpoints.elevation.km,
        "velocity_kms": np.linalg.norm(velocity, axis=0),
    })


def propagate_satellite(satellite, hours=24, points=360):
    """Return actual SGP4-propagated telemetry for an EarthSatellite."""
    ts = load.timescale()
    now = ts.now()
    offsets = np.linspace(0, hours / 24, points)
    times = ts.tt_jd(now.tt + offsets)
    state = satellite.at(times)
    subpoints = state.subpoint()
    return pd.DataFrame({
        "time": pd.to_datetime(times.utc_iso(), utc=True),
        "latitude": subpoints.latitude.degrees,
        "longitude": subpoints.longitude.degrees,
        "altitude_km": subpoints.elevation.km,
        "velocity_kms": np.linalg.norm(state.velocity.km_per_s, axis=0),
    })


def propagate_orbit_3d(satellite, hours=24, points=240):
    """Return SGP4/Skyfield state vectors for a physically meaningful 3D view.

    ``x_km``, ``y_km`` and ``z_km`` are the propagated geocentric vectors;
    they are deliberately not reconstructed from plotted orbital elements.
    The ground-track vectors are each state vector projected onto the Earth
    reference sphere, so they remain aligned with the propagated trajectory.
    """
    ts = load.timescale()
    now = ts.now()
    offsets = np.linspace(0, hours / 24, points)
    times = ts.tt_jd(now.tt + offsets)
    state = satellite.at(times)
    position = state.position.km
    radius = np.linalg.norm(position, axis=0)
    earth_radius_km = 6378.135
    ground_scale = earth_radius_km / radius
    subpoints = state.subpoint()
    return pd.DataFrame({
        "time": pd.to_datetime(times.utc_iso(), utc=True),
        "x_km": position[0],
        "y_km": position[1],
        "z_km": position[2],
        "ground_x_km": position[0] * ground_scale,
        "ground_y_km": position[1] * ground_scale,
        "ground_z_km": position[2] * ground_scale,
        "latitude": subpoints.latitude.degrees,
        "longitude": subpoints.longitude.degrees,
        "altitude_km": radius - earth_radius_km,
        "velocity_kms": np.linalg.norm(state.velocity.km_per_s, axis=0),
    })
