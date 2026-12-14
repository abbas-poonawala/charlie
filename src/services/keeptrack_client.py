"""
keeptrack_client.py — Shared KeepTrack API (https://api.keeptrack.space) client.

This module is the SINGLE place in the codebase that talks to KeepTrack.
Every module that used to call CelesTrak directly (live_collision_risk.py,
debris_catalog.py, live_tracking.py, satellite_tracker_server.py, ...) now
goes through the functions here instead.

WHY KEEPTRACK INSTEAD OF CELESTRAK
-----------------------------------
KeepTrack (https://keeptrack.space) publishes a documented v4 REST API at
https://api.keeptrack.space/v4/docs backed by the same catalog data that
powers the KeepTrack 3D viewer (63,000+ tracked payloads/rocket
bodies/debris, combined from multiple sources). Relevant endpoints:

  * GET /v4/sats/brief
        Bulk endpoint. Returns TLE + name + object type + purpose +
        country + launch date for every actively tracked object in one
        response. Refreshes at most hourly -- cache it, don't poll it.
        Supports conditional GET via ETag / If-None-Match, and there is a
        companion GET /v4/sats/brief/last-update to check freshness
        without downloading the full payload.

  * GET /v4/sat/{norad_id}/omm
        Single-object lookup. Returns a CCSDS Orbit Mean-Elements Message
        (OMM) record for one NORAD ID -- works even for new 9-digit IDs
        that don't have a classic 5-digit TLE yet. This is for occasional,
        one-off lookups only: KeepTrack explicitly treats walking this
        endpoint across many IDs in a loop as scraping and will ban the
        key. For bulk/group-style access (what CelesTrak's GROUP= query
        used to give us), use /v4/sats/brief and filter locally instead.

AUTHENTICATION
---------------
Every request needs an API key (free, from https://keeptrack.space --
open the user menu -> "API Key"). This client reads it from the
KEEPTRACK_API_KEY environment variable and sends it as the `X-API-Key`
header. There is no working fallback without a key: if the variable is
unset, every function here raises a clear RuntimeError up front rather
than silently failing deep inside a pipeline.

FIELD-NAME CAVEAT
-------------------
KeepTrack's public marketing/docs pages describe *what* /v4/sats/brief
and /v4/sat/{id}/omm return (TLE, name, type, purpose, country, launch
date -- and, for /omm, a standard CCSDS OMM record) but do not spell out
every exact JSON key. This client is written defensively against the
handful of key spellings that are realistic for each field (the OMM ones
follow the CCSDS/Space-Track standard, which KeepTrack's docs say map
"straight into OOTK, no fixed-width parsing required"). If you find the
live API uses different key names than the candidates below, update the
`_FIELD_ALIASES` / `_TLE_FIELD_ALIASES` tables -- everything else in this
file is written in terms of those tables, so a schema tweak is a one-place
fix.
"""
from __future__ import annotations

import os
import time
import warnings
from typing import Dict, List, Optional, Tuple

import requests

try:
    from sgp4.omm import initialize as _omm_initialize
    from sgp4.exporter import export_tle as _export_tle
    from sgp4.api import Satrec as _Satrec
    _SGP4_OMM_AVAILABLE = True
except ImportError:  # pragma: no cover - environment without a recent sgp4
    _SGP4_OMM_AVAILABLE = False

BASE_URL = "https://api.keeptrack.space/v4"
DEFAULT_TIMEOUT = 30

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    """Return the KeepTrack API key from the environment, or raise.

    Get a free key at https://keeptrack.space (user menu -> "API Key")
    and set it with e.g. `export KEEPTRACK_API_KEY=kt_...`.
    """
    api_key = os.environ.get("KEEPTRACK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "KEEPTRACK_API_KEY is not set. Get a free API key at "
            "https://keeptrack.space (user menu -> \"API Key\") and set it "
            "as an environment variable before fetching live satellite data."
        )
    return api_key


def _headers() -> Dict[str, str]:
    return {
        "X-API-Key": get_api_key(),
        "User-Agent": "OrbitScreen/1.0 (+https://api.keeptrack.space)",
        "Accept": "application/json",
    }


# ---------------------------------------------------------------------------
# OMM -> TLE conversion
# ---------------------------------------------------------------------------
# CCSDS/Space-Track-standard OMM keys -> the couple of alternate spellings
# it's realistic for an API to use instead. sgp4.omm.initialize() expects
# the canonical (left-hand) key, so we normalize into that before handing
# the record off to it.
_OMM_KEY_ALIASES: Dict[str, List[str]] = {
    "NORAD_CAT_ID": ["NORAD_CAT_ID", "noradCatId", "norad_id", "satnum"],
    "OBJECT_NAME": ["OBJECT_NAME", "objectName", "name"],
    "OBJECT_ID": ["OBJECT_ID", "objectId", "object_id", "intlDes", "internationalDesignator",
                  "international_designator", "intldesg", "COSPAR_ID", "cosparId"],
    "EPOCH": ["EPOCH", "epoch"],
    "MEAN_MOTION": ["MEAN_MOTION", "meanMotion"],
    "ECCENTRICITY": ["ECCENTRICITY", "eccentricity"],
    "INCLINATION": ["INCLINATION", "inclination"],
    "RA_OF_ASC_NODE": ["RA_OF_ASC_NODE", "raan", "raOfAscNode"],
    "ARG_OF_PERICENTER": ["ARG_OF_PERICENTER", "argOfPericenter", "argp"],
    "MEAN_ANOMALY": ["MEAN_ANOMALY", "meanAnomaly"],
    "BSTAR": ["BSTAR", "bstar"],
    "MEAN_MOTION_DOT": ["MEAN_MOTION_DOT", "meanMotionDot", "ndot"],
    "MEAN_MOTION_DDOT": ["MEAN_MOTION_DDOT", "meanMotionDdot", "nddot"],
    "EPHEMERIS_TYPE": ["EPHEMERIS_TYPE", "ephemerisType"],
    "CLASSIFICATION_TYPE": ["CLASSIFICATION_TYPE", "classificationType"],
    "ELEMENT_SET_NO": ["ELEMENT_SET_NO", "elementSetNo"],
    "REV_AT_EPOCH": ["REV_AT_EPOCH", "revAtEpoch"],
}

_OMM_DEFAULTS: Dict[str, object] = {
    "EPHEMERIS_TYPE": "0",
    "CLASSIFICATION_TYPE": "U",
    "ELEMENT_SET_NO": "999",
    "REV_AT_EPOCH": "0",
    "MEAN_MOTION_DOT": "0",
    "MEAN_MOTION_DDOT": "0",
    "BSTAR": "0",
}


def _normalize_epoch(raw_epoch: object) -> str:
    """sgp4.omm.initialize() parses EPOCH with the exact format
    '%Y-%m-%dT%H:%M:%S.%f' (fractional seconds required). Real-world APIs
    are inconsistent about trailing 'Z', missing fractional seconds, or a
    space instead of 'T' -- normalize whatever we're given into the one
    format sgp4 will actually accept.
    """
    import datetime as _dt

    text = str(raw_epoch).strip()
    if text.endswith("Z"):
        text = text[:-1]
    text = text.replace(" ", "T")

    candidate_formats = (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    )
    for fmt in candidate_formats:
        try:
            parsed = _dt.datetime.strptime(text, fmt)
            return parsed.strftime("%Y-%m-%dT%H:%M:%S.%f")
        except ValueError:
            continue

    raise ValueError(
        f"Could not parse OMM EPOCH value {raw_epoch!r} into a datetime. "
        f"If KeepTrack uses a different epoch format, extend "
        f"_normalize_epoch() in keeptrack_client.py."
    )


def _normalize_omm_record(raw: dict) -> dict:
    """Map an OMM record from any of the realistic key spellings onto the
    canonical CCSDS keys that sgp4.omm.initialize() expects."""
    normalized: Dict[str, object] = {}
    for canonical, aliases in _OMM_KEY_ALIASES.items():
        for alias in aliases:
            if alias in raw and raw[alias] not in (None, ""):
                normalized[canonical] = raw[alias]
                break
        else:
            if canonical in _OMM_DEFAULTS:
                normalized[canonical] = _OMM_DEFAULTS[canonical]

    if "EPOCH" in normalized:
        normalized["EPOCH"] = _normalize_epoch(normalized["EPOCH"])

    # OBJECT_ID (international designator, e.g. "1998-067A") only feeds a
    # cosmetic metadata field on the Satrec (sat.intldesg) -- it has no
    # effect on propagation. If KeepTrack's record doesn't carry one,
    # synthesize a placeholder from the NORAD ID rather than failing the
    # whole fetch over a field that doesn't change the orbit math.
    if "OBJECT_ID" not in normalized and "NORAD_CAT_ID" in normalized:
        normalized["OBJECT_ID"] = f"9999-{str(normalized['NORAD_CAT_ID'])[-3:].zfill(3)}A"

    missing = [k for k in ("NORAD_CAT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY",
                            "INCLINATION", "RA_OF_ASC_NODE", "ARG_OF_PERICENTER",
                            "MEAN_ANOMALY", "OBJECT_ID")
               if k not in normalized]
    if missing:
        raise ValueError(
            f"OMM record from KeepTrack is missing required field(s) {missing}. "
            f"Raw keys seen: {sorted(raw.keys())}. If KeepTrack's real field "
            f"names differ from what this client expects, update "
            f"_OMM_KEY_ALIASES in keeptrack_client.py."
        )
    return normalized


def omm_to_tle(omm: dict) -> Tuple[str, str, str]:
    """Convert a KeepTrack OMM record into (name, tle_line1, tle_line2).

    Downstream code across this project (skyfield's EarthSatellite,
    NORAD-ID parsing from column offsets, etc.) is written in terms of
    classic TLE line pairs, so we reconstruct them here rather than
    threading OMM fields through every consumer.
    """
    if not _SGP4_OMM_AVAILABLE:
        raise RuntimeError(
            "sgp4>=2.20 is required to convert KeepTrack OMM records into "
            "TLE lines (sgp4.omm / sgp4.exporter). Run `pip install -U sgp4`."
        )
    name = None
    for alias in _OMM_KEY_ALIASES["OBJECT_NAME"]:
        if omm.get(alias):
            name = str(omm[alias])
            break
    normalized = _normalize_omm_record(omm)
    satrec = _Satrec()
    _omm_initialize(satrec, normalized)
    line1, line2 = _export_tle(satrec)
    norad_id = normalized.get("NORAD_CAT_ID", "?")
    return name or f"NORAD {norad_id}", line1, line2


# ---------------------------------------------------------------------------
# Single-object lookup: GET /v4/sat/{id}/omm
# ---------------------------------------------------------------------------
def fetch_tle_by_norad_id(norad_id: int, timeout: int = DEFAULT_TIMEOUT) -> Tuple[str, str, str]:
    """Fetch the current TLE for one NORAD catalog ID from KeepTrack.

    Returns (object_name, tle_line1, tle_line2). This hits the
    single-object /v4/sat/{id}/omm endpoint -- fine for occasional lookups
    of one target satellite, but per KeepTrack's usage policy this must
    NOT be called in a loop across many IDs (that's scraping and will get
    the key banned). Use fetch_all_satellites_brief()/fetch_group_tles()
    for anything bulk.
    """
    url = f"{BASE_URL}/sat/{norad_id}/omm"
    resp = requests.get(url, headers=_headers(), timeout=timeout)
    resp.raise_for_status()
    omm = resp.json()
    if isinstance(omm, list):
        if not omm:
            raise ValueError(f"KeepTrack returned no OMM record for NORAD {norad_id}.")
        omm = omm[0]
    return omm_to_tle(omm)


def fetch_satcat_metadata(norad_id: int, timeout: int = DEFAULT_TIMEOUT) -> dict:
    """Fetch catalog metadata (launch date, object type, country, etc.) for
    a NORAD ID from KeepTrack, shaped like the CelesTrak SATCAT record this
    project's downstream code (predict_live.py, orbitscreen_lifetime_pipeline.py)
    expects: at minimum LAUNCH_DATE and OPS_STATUS_CODE keys.

    KeepTrack's OMM record doesn't carry CelesTrak's exact OPS_STATUS_CODE
    letter codes (that's a CelesTrak/Space-Track SATCAT-specific field), so
    we approximate it from whatever activity/decay signal KeepTrack does
    provide. If you have a live API key, check the real field names against
    _SATCAT_FIELD_ALIASES below and adjust if KeepTrack uses different ones.
    """
    url = f"{BASE_URL}/sat/{norad_id}/omm"
    resp = requests.get(url, headers=_headers(), timeout=timeout)
    resp.raise_for_status()
    record = resp.json()
    if isinstance(record, list):
        if not record:
            raise ValueError(f"KeepTrack returned no record for NORAD {norad_id}.")
        record = record[0]
    return _extract_satcat_fields(record)


_SATCAT_FIELD_ALIASES: Dict[str, List[str]] = {
    "LAUNCH_DATE": ["LAUNCH_DATE", "launchDate", "launch_date"],
    "OBJECT_TYPE": ["OBJECT_TYPE", "objectType", "type"],
    "COUNTRY_CODE": ["COUNTRY_CODE", "countryCode", "country", "OWNER"],
    "OBJECT_NAME": ["OBJECT_NAME", "objectName", "name"],
    "NORAD_CAT_ID": ["NORAD_CAT_ID", "noradCatId", "norad_id"],
    "DECAY_DATE": ["DECAY_DATE", "decayDate", "decay_date"],
    "ACTIVE": ["ACTIVE", "active", "isActive"],
}


def _extract_satcat_fields(record: dict) -> dict:
    out: Dict[str, str] = {}
    for canonical, aliases in _SATCAT_FIELD_ALIASES.items():
        for alias in aliases:
            if alias in record and record[alias] not in (None, ""):
                out[canonical] = record[alias]
                break

    # Approximate CelesTrak's single-letter OPS_STATUS_CODE:
    #   '+' operational, 'D' decayed, 'X' unknown -- collapsed from
    #   whatever activity/decay signal KeepTrack's record actually has.
    if "OPS_STATUS_CODE" not in out:
        if out.get("DECAY_DATE"):
            out["OPS_STATUS_CODE"] = "D"
        elif "ACTIVE" in out:
            out["OPS_STATUS_CODE"] = "+" if out["ACTIVE"] in (True, "true", "True", 1, "1") else "D"
        else:
            out["OPS_STATUS_CODE"] = "X"  # unknown -- KeepTrack didn't give us a clear signal

    out.setdefault("LAUNCH_DATE", "")
    return out


# ---------------------------------------------------------------------------
# Bulk catalog: GET /v4/sats/brief
# ---------------------------------------------------------------------------
_BRIEF_CACHE: Optional[List[dict]] = None
_BRIEF_CACHE_TIME: float = 0.0
BRIEF_CACHE_TTL_SECONDS = 3600  # KeepTrack refreshes /v4/sats/brief at most hourly


def clear_cache() -> None:
    """Drop the cached bulk catalog, forcing a fresh /v4/sats/brief pull."""
    global _BRIEF_CACHE, _BRIEF_CACHE_TIME
    _BRIEF_CACHE = None
    _BRIEF_CACHE_TIME = 0.0


def fetch_all_satellites_brief(timeout: int = 90, force_refresh: bool = False) -> List[dict]:
    """Fetch the full bulk catalog from GET /v4/sats/brief, cached in-memory
    for BRIEF_CACHE_TTL_SECONDS (KeepTrack itself only refreshes this
    endpoint hourly, so re-fetching more often than that has no benefit
    and risks the rate limit / scraping policy).
    """
    global _BRIEF_CACHE, _BRIEF_CACHE_TIME
    now = time.time()
    if not force_refresh and _BRIEF_CACHE is not None and (now - _BRIEF_CACHE_TIME) < BRIEF_CACHE_TTL_SECONDS:
        return _BRIEF_CACHE

    url = f"{BASE_URL}/sats/brief"
    resp = requests.get(url, headers=_headers(), timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    # Tolerate either a bare list or a wrapper object like {"satellites": [...]}
    if isinstance(payload, dict):
        for key in ("satellites", "sats", "data", "results"):
            if key in payload and isinstance(payload[key], list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise ValueError(
            "Unexpected response shape from GET /v4/sats/brief -- expected a "
            f"JSON list (or a dict wrapping one); got {type(payload).__name__}."
        )

    _BRIEF_CACHE = payload
    _BRIEF_CACHE_TIME = now
    return payload


_TLE_LINE_ALIASES = {
    "line1": ["TLE_LINE1", "tle1", "tleLine1", "line1", "TLE1"],
    "line2": ["TLE_LINE2", "tle2", "tleLine2", "line2", "TLE2"],
}


def _brief_record_to_tle(record: dict) -> Optional[Tuple[str, str, str]]:
    """Pull (name, line1, line2) out of one /v4/sats/brief record.

    Tries a raw TLE pair first (cheapest); falls back to building the TLE
    from OMM-shaped fields on the same record if raw lines aren't present.
    """
    line1 = next((record[k] for k in _TLE_LINE_ALIASES["line1"] if record.get(k)), None)
    line2 = next((record[k] for k in _TLE_LINE_ALIASES["line2"] if record.get(k)), None)
    name = next((str(record[k]) for k in _OMM_KEY_ALIASES["OBJECT_NAME"] if record.get(k)), None)

    if line1 and line2:
        return name or "UNKNOWN", line1, line2

    try:
        return omm_to_tle(record)
    except Exception:
        return None


def _record_name(record: dict) -> str:
    for k in _OMM_KEY_ALIASES["OBJECT_NAME"]:
        if record.get(k):
            return str(record[k]).upper()
    return ""


def _record_type(record: dict) -> str:
    for k in _SATCAT_FIELD_ALIASES["OBJECT_TYPE"]:
        if record.get(k):
            return str(record[k]).upper()
    return ""


# ---------------------------------------------------------------------------
# "Group" filters -- reproduce the handful of CelesTrak GROUP= catalogs this
# project used to query, but computed locally against the bulk KeepTrack
# catalog instead of hitting a per-group endpoint (KeepTrack has no direct
# equivalent to CelesTrak's GROUP query parameter).
# ---------------------------------------------------------------------------
# THE CONJUNCTION-SCREENING BUG: KeepTrack's bulk /v4/sats/brief response
# encodes object type as a small INTEGER code, not a string. KeepTrack's own
# published sample code confirms this directly ("type 1 = payload. Skip
# rocket bodies and debris..." -- filtering with `entry.type === 1`;
# https://keeptrack.space/api). _record_type() above stringifies whatever it
# finds via str(record[k]).upper(), so an integer 1 becomes "1" -- which
# never matches the string set ("PAYLOAD", "ACTIVE", "SATELLITE") this check
# used to compare against exclusively. That silently zeroed out the "active"
# group -- by far the largest and most relevant group for conjunction
# screening (every operational payload) -- on every real call, regardless of
# what's actually in orbit near the target. Handle both encodings the way
# the rest of this file already handles multiple realistic field spellings.
_ACTIVE_PAYLOAD_TYPE_CODE = 1  # per KeepTrack's own sample code above
_ACTIVE_PAYLOAD_TYPE_STRINGS = ("PAYLOAD", "ACTIVE", "SATELLITE")


def _is_active_payload(record: dict) -> bool:
    raw_type = None
    for k in _SATCAT_FIELD_ALIASES["OBJECT_TYPE"]:
        if k in record and record[k] not in (None, ""):
            raw_type = record[k]
            break
    if raw_type is None:
        return False

    # Numeric code (int/float, or a numeric string like "1")
    if isinstance(raw_type, (int, float)) and not isinstance(raw_type, bool):
        return int(raw_type) == _ACTIVE_PAYLOAD_TYPE_CODE
    if isinstance(raw_type, str) and raw_type.strip().lstrip("-").isdigit():
        return int(raw_type.strip()) == _ACTIVE_PAYLOAD_TYPE_CODE

    # String spelling fallback (in case KeepTrack ever returns one)
    return raw_type.strip().upper() in _ACTIVE_PAYLOAD_TYPE_STRINGS


def _is_space_station(record: dict) -> bool:
    name = _record_name(record)
    return any(token in name for token in ("ISS", "ZARYA", "TIANGONG", "CSS (TIANHE)", "TIANHE"))


def _debris_field_filter(*name_tokens: str):
    def _match(record: dict) -> bool:
        name = _record_name(record)
        return all(tok in name for tok in name_tokens) and "DEB" in name
    return _match


# Mirrors the CELESTRAK_GROUPS / DEFAULT_GROUPS lists that used to be sent
# as CelesTrak's GROUP= query parameter.
GROUP_FILTERS = {
    "active": _is_active_payload,
    "stations": _is_space_station,
    "cosmos-1408-debris": _debris_field_filter("COSMOS", "1408"),
    "fengyun-1c-debris": _debris_field_filter("FENGYUN", "1C"),
    "iridium-33-debris": _debris_field_filter("IRIDIUM", "33"),
    "cosmos-2251-debris": _debris_field_filter("COSMOS", "2251"),
}


def fetch_group_tles(group: str, timeout: int = 90) -> List[Tuple[str, str, str]]:
    """Return [(name, line1, line2), ...] for every object in the bulk
    KeepTrack catalog matching the given logical "group" (one of the keys
    in GROUP_FILTERS). This replaces CelesTrak's `?GROUP=<name>` query --
    KeepTrack's API doesn't have a matching per-group endpoint, so instead
    we pull the full /v4/sats/brief catalog once (cached) and filter it
    client-side.
    """
    match = GROUP_FILTERS.get(group)
    if match is None:
        warnings.warn(
            f"Unknown group '{group}' -- no local filter defined for it in "
            f"keeptrack_client.GROUP_FILTERS. Returning an empty list."
        )
        return []

    try:
        catalog = fetch_all_satellites_brief(timeout=timeout)
    except Exception as e:
        warnings.warn(f"Could not fetch KeepTrack bulk catalog for group '{group}': {e}")
        return []

    objects: List[Tuple[str, str, str]] = []
    for record in catalog:
        try:
            if not match(record):
                continue
        except Exception:
            continue
        tle = _brief_record_to_tle(record)
        if tle is not None:
            objects.append(tle)
    return objects


def fetch_catalog(groups: Optional[List[str]] = None) -> List[Tuple[str, str, str]]:
    """Fetch and combine TLEs across multiple logical groups (see
    GROUP_FILTERS). Groups that fail are skipped with a warning rather
    than aborting the whole catalog pull.
    """
    if groups is None:
        groups = list(GROUP_FILTERS.keys())

    combined: List[Tuple[str, str, str]] = []
    errors: List[str] = []
    for group in groups:
        try:
            group_objects = fetch_group_tles(group)
            if not group_objects:
                errors.append(f"{group}: no objects returned")
            combined.extend(group_objects)
        except Exception as e:
            errors.append(f"{group}: {e}")
            warnings.warn(f"Could not fetch group '{group}': {e}")

    if not combined and errors:
        raise RuntimeError(
            "Failed to fetch ANY group from KeepTrack. This usually means "
            f"no network access to api.keeptrack.space, or a missing/invalid "
            f"KEEPTRACK_API_KEY. Errors: {errors}"
        )

    return combined
