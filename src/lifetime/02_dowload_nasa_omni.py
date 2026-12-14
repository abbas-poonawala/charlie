"""Download daily OMNI 2 space-weather data from NASA SPDF.

This uses SPDF's published daily ASCII file directly instead of CDAWeb's
HAPI service. It is more suitable for a full historical daily feature table.
"""

from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "omni"
OUTPUT_FILE = OUTPUT_DIR / "omni_daily.csv"

OMNI_DAILY_URL = (
    "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni_01_av.dat"
)
TIMEOUT_SECONDS = 45


def build_session() -> requests.Session:
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": "OrbitScreen/1.0 research data pipeline"})
    return session


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading NASA SPDF OMNI 2 daily data...")

    try:
        response = build_session().get(OMNI_DAILY_URL, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not reach NASA SPDF. This is a network/DNS/firewall issue, "
            "not a data-format issue. Try opening the URL in a browser on the "
            "same machine or allow spdf.gsfc.nasa.gov through the network."
        ) from exc

    # OMNI's daily file has the same fixed-width record layout as hourly OMNI.
    # Word positions: 1=year, 2=day, 39=Kp, 40=sunspot number, 41=Dst,
    # 50=Ap, 51=F10.7. Whitespace parsing is safe because every field is numeric.
    omni = pd.read_csv(
        StringIO(response.text),
        sep=r"\s+",
        header=None,
        usecols=[0, 1, 38, 39, 40, 49, 50],
        names=["year", "day_of_year", "kp_x10", "sunspot_number", "dst_nt", "ap_nt", "f107_sfu"],
        engine="python",
    )

    omni["timestamp"] = pd.to_datetime(
        omni["year"].astype(str) + omni["day_of_year"].astype(str).str.zfill(3),
        format="%Y%j",
        utc=True,
        errors="coerce",
    )

    # NASA's OMNI files use 9-filled values for missing measurements.
    fill_values = {
        "kp_x10": 99,
        "sunspot_number": 999,
        "dst_nt": 99999,
        "ap_nt": 999,
        "f107_sfu": 999.9,
    }
    for column, fill_value in fill_values.items():
        omni[column] = pd.to_numeric(omni[column], errors="coerce")
        omni.loc[omni[column] >= fill_value, column] = pd.NA

    omni = omni.dropna(subset=["timestamp"]).drop(columns=["year", "day_of_year"])
    omni = omni.sort_values("timestamp").drop_duplicates("timestamp")
    omni.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved {len(omni):,} daily OMNI records to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
