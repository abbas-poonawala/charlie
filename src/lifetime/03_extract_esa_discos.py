import os
import time
import requests
import pandas as pd
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

API_TOKEN = os.getenv("DISCOS_API_TOKEN")

if not API_TOKEN:
    raise RuntimeError(
        "DISCOS API token is missing. Create a DISCOSweb API token, then set "
        "DISCOS_API_TOKEN in the shell before running this script."
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "orbital_decay_dataset.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "discos"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = OUTPUT_DIR / "discos_objects.csv"
REQUEST_DELAY_SECONDS = 0.2
REQUEST_TIMEOUT_SECONDS = 30
# Set DISCOS_MAX_OBJECTS=10 for a quick connectivity/schema test.
MAX_OBJECTS = int(os.getenv("DISCOS_MAX_OBJECTS", "0")) or None

# --------------------------------------------------
# LOAD NORAD IDS
# --------------------------------------------------

decay = pd.read_csv(INPUT_FILE)

norad_ids = (
    decay["norad_id"]
    .dropna()
    .astype(int)
    .unique()
)

print(
    f"Objects to retrieve: "
    f"{len(norad_ids):,}"
)

# --------------------------------------------------
# API SETTINGS
# --------------------------------------------------

BASE_URL = "https://discosweb.esoc.esa.int/api"

headers = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Accept": "application/vnd.api+json",
    "DiscosWeb-Api-Version": "2",
}

retry = Retry(
    total=4,
    backoff_factor=1.5,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=("GET",),
)
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=retry))
session.headers.update(headers)

if MAX_OBJECTS is not None:
    norad_ids = norad_ids[:MAX_OBJECTS]
    print(f"TEST MODE: limited to {len(norad_ids):,} objects.")

# --------------------------------------------------
# DOWNLOAD OBJECT DATA
# --------------------------------------------------

records = []

for i, norad_id in enumerate(norad_ids, 1):

    print(
        f"[{i}/{len(norad_ids)}] "
        f"NORAD {norad_id}"
    )

    url = f"{BASE_URL}/objects"

    params = {
        # DISCOS uses an expression language in one `filter` parameter.
        # `satno` is its NORAD catalogue-number field.
        "filter": f"eq(satno,{norad_id})",
        "page[size]": 1,
    }

    try:

        r = session.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        if r.status_code == 400:
            raise RuntimeError(
                "DISCOS rejected the query. Response: " + r.text[:500]
            )

        if r.status_code == 404:
            print("  No DISCOS record.")
            continue

        r.raise_for_status()

        data = r.json()

        for item in data.get("data", []):

            attrs = item.get(
                "attributes",
                {}
            )

            attrs["norad_id"] = norad_id
records.append(attrs)

print(f"Records collected: {len(records):,}")

if len(records) % 100 == 0:
    print(f"Saving checkpoint at {len(records):,} records...")

    pd.DataFrame(records).to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"Checkpoint saved: {OUTPUT_FILE}")

time.sleep(REQUEST_DELAY_SECONDS)

except Exception as e:

    print(
        f"Failed NORAD {norad_id}: {e}"
    )

        # A malformed query affects every object. Stop immediately instead
        # of spending hours issuing tens of thousands of identical failures.
        if i == 1:
            raise RuntimeError(
                "The first DISCOS query failed; stopping before bulk retrieval."
            ) from e

# --------------------------------------------------
# SAVE
# --------------------------------------------------

if records:

    df = pd.DataFrame(records)

    output = (
        OUTPUT_FILE
    )

    df.to_csv(
        output,
        index=False
    )

    print(
        f"\nSaved {len(df):,} records."
    )

else:

    print(
        "No DISCOS records were retrieved."
    )
