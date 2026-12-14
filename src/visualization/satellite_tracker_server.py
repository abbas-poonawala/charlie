"""Serve the standalone Three.js satellite tracker with a safe KeepTrack TLE proxy.

Run from the repository root:

    python src/visualization/satellite_tracker_server.py

Then open http://127.0.0.1:8765/satellite-tracker.html.  The proxy exists
for two reasons: (1) KeepTrack's API (like CelesTrak's before it) does not
send browser CORS headers, and (2) KeepTrack requires an API key
(KEEPTRACK_API_KEY, see src/services/keeptrack_client.py) that must stay
server-side rather than being embedded in client-side JS. SGP4 propagation
still happens entirely in the browser via satellite.js.
"""
from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import requests


ROOT = Path(__file__).resolve().parents[2]
STATIC_ROOT = ROOT / "app" / "static"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.services import keeptrack_client


def _fetch_tle_via_keeptrack(norad_id: str) -> dict[str, str]:
    try:
        name, line1, line2 = keeptrack_client.fetch_tle_by_norad_id(int(norad_id), timeout=15)
    except Exception as exc:
        raise ValueError(f"KeepTrack returned no valid TLE for NORAD {norad_id}: {exc}") from exc
    return {"noradId": norad_id, "name": name, "tle1": line1, "tle2": line2, "source": "KeepTrack"}


class TrackerRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_ROOT), **kwargs)

    def _send_json(self, status: HTTPStatus, data: dict[str, str]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib hook name
        path = urlparse(self.path).path
        prefix = "/api/tle/"
        if not path.startswith(prefix):
            return super().do_GET()

        norad_id = path.removeprefix(prefix)
        if not norad_id.isdigit() or not 0 < int(norad_id) <= 999_999_999:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "NORAD catalog number must be a positive integer up to 9 digits."})
            return
        try:
            self._send_json(HTTPStatus.OK, _fetch_tle_via_keeptrack(norad_id))
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib API name
        print(f"[satellite-tracker] {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the OrbitScreen standalone satellite tracker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), TrackerRequestHandler)
    print(f"Satellite tracker: http://{args.host}:{args.port}/satellite-tracker.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSatellite tracker stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
