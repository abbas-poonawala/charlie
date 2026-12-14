"""
spacetrack_fetch.py — Download SATCAT data via the real Space-Track REST API

Uses the official 'spacetrack' Python library (pip install spacetrack),
which correctly handles login, session cookies, and Space-Track's rate
limiting automatically — don't hand-roll raw requests.Session() login for
this; the library already does it correctly and safely.

IMPORTANT — rate limit policy (Space-Track will suspend accounts that
violate this): "Do not send hundreds of individual queries... use the API
as efficiently as possible, combining queries for multiple objects using
comma-delimited lists where appropriate." This script pulls the FULL
catalog in one query, not per-object — the correct way to do this.

Run this on your own machine — space-track.org isn't reachable from this
sandbox (same restriction hit earlier with KeepTrack's bulk endpoints).
"""

from spacetrack import SpaceTrackClient
import pandas as pd
import getpass

def fetch_full_satcat(username: str, password: str) -> pd.DataFrame:
    """
    Pulls the full SATCAT (all cataloged objects, decayed and active)
    in a single authenticated query, similar underlying data to KeepTrack's
    bulk /v4/sats/brief catalog but via the proper authenticated
    Space-Track API — no bot-blocking, and this is one of the same
    upstream sources KeepTrack itself combines data from.
    """
    st = SpaceTrackClient(identity=username, password=password)

    # format='csv' returns a raw CSV string; parse directly into pandas.
    # No per-object looping — one request for the whole catalog, per
    # Space-Track's stated usage policy above.
    csv_data = st.satcat(format="csv")

    from io import StringIO
    df = pd.read_csv(StringIO(csv_data), low_memory=False)
    return df


def fetch_gp_history(username: str, password: str, norad_id: int) -> pd.DataFrame:
    """
    Pulls FULL historical TLE/GP data for a single satellite — this is
    the API replacement for the manual planet4589.org browsing used in
    process_tle_history.py. One call per satellite here is appropriate
    per Space-Track's own usage guidance (it's the per-object history
    endpoint, not the bulk catalog).
    """
    st = SpaceTrackClient(identity=username, password=password)
    # gp_history holds the full archive of orbital elements over time,
    # unlike gp/gp_latest which only holds the CURRENT element set.
    csv_data = st.gp_history(norad_cat_id=norad_id, format="csv",
                               orderby="epoch asc")
    from io import StringIO
    df = pd.read_csv(StringIO(csv_data), low_memory=False)
    return df


if __name__ == "__main__":
    print("Space-Track credentials (never hardcode these in a script you share):")
    username = input("Username (email): ")
    password = getpass.getpass("Password: ")

    print("\nFetching full SATCAT (one request, per usage policy)...")
    try:
        satcat_df = fetch_full_satcat(username, password)
        satcat_df.to_csv("satcat_from_spacetrack_api.csv", index=False)
        print(f"Saved {len(satcat_df)} rows to satcat_from_spacetrack_api.csv")
    except Exception as e:
        print(f"Failed: {e}")
        print("Check credentials, and confirm your account has been approved")
        print("(Space-Track registration requires manual approval before first use).")

    # Example: pull full historical TLE series for one satellite,
    # replacing the manual planet4589 browsing step
    print("\nExample: fetching full GP history for ISS (NORAD 25544)...")
    try:
        iss_history = fetch_gp_history(username, password, 25544)
        print(f"Retrieved {len(iss_history)} historical TLE records for ISS.")
        # Space-Track's GP class follows the CCSDS OMM standard field names:
        # APOAPSIS/PERIAPSIS (not APOGEE/PERIGEE), EPOCH, ECCENTRICITY, etc.
        expected_cols = ["EPOCH", "PERIAPSIS", "APOAPSIS", "INCLINATION", "PERIOD"]
        available = [c for c in expected_cols if c in iss_history.columns]
        missing = [c for c in expected_cols if c not in iss_history.columns]
        if missing:
            print(f"Note: columns {missing} not found — actual columns are:")
            print(list(iss_history.columns))
        if available:
            print(iss_history[available].head())
    except Exception as e:
        print(f"Failed: {e}")
