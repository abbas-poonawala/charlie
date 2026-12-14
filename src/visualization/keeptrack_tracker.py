"""KeepTrack Satellite Tracker component for Streamlit.

Consolidates the standalone satellite-tracker.html into Streamlit with
full KeepTrack SGP4 astrodynamic propagation, dynamic GMST Earth rotation,
prograde/LVLH attitude basis, real-time HUD telemetry, and interactive controls.
"""
from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parents[2]
STATIC_ROOT = ROOT / "app" / "static"


@lru_cache(maxsize=1)
def _load_static_assets() -> dict[str, str]:
    """Load and cache local JS files and base64 Earth texture."""
    three_js = (STATIC_ROOT / "three.min.js").read_text(encoding="utf-8")
    
    satellite_path = STATIC_ROOT / "satellite.min.js"
    if satellite_path.exists():
        satellite_js = satellite_path.read_text(encoding="utf-8")
    else:
        satellite_js = ""

    keeptrack_js = (STATIC_ROOT / "keeptrack-satellite-tracker.js").read_text(encoding="utf-8")

    texture_path = STATIC_ROOT / "earth-texture.png"
    if texture_path.exists():
        raw_bytes = texture_path.read_bytes()
        earth_texture_b64 = "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")
    else:
        earth_texture_b64 = ""

    return {
        "three_js": three_js,
        "satellite_js": satellite_js,
        "keeptrack_js": keeptrack_js,
        "earth_texture_b64": earth_texture_b64,
    }


def render_keeptrack_tracker(
    norad_id: int | str = 25544,
    name: Optional[str] = None,
    tle_line1: Optional[str] = None,
    tle_line2: Optional[str] = None,
    height: int = 650,
    initial_frame: bool = True,
) -> None:
    """Render the consolidated KeepTrack satellite tracker in Streamlit.
    
    Parameters
    ----------
    norad_id : int or str
        NORAD catalog ID (default: 25544 for ISS).
    name : str, optional
        Satellite display name.
    tle_line1 : str, optional
        First line of Two-Line Element set.
    tle_line2 : str, optional
        Second line of Two-Line Element set.
    height : int
        Iframe container height in pixels.
    initial_frame : bool
        Whether to frame the satellite using KeepTrack default angles on mount.
    """
    assets = _load_static_assets()
    
    initial_tle_payload = None
    if tle_line1 and tle_line2:
        initial_tle_payload = {
            "noradId": str(norad_id),
            "name": str(name or f"NORAD {norad_id}"),
            "tle1": str(tle_line1).strip(),
            "tle2": str(tle_line2).strip(),
            "source": "KeepTrack / OrbitScreen Live State",
        }

    initial_tle_json = json.dumps(initial_tle_payload).replace("<", "\\u003c")
    initial_norad_str = str(norad_id or "25544").strip()
    earth_texture_js = json.dumps(assets["earth_texture_b64"])

    satellite_cdn_fallback = ""
    if not assets["satellite_js"]:
        satellite_cdn_fallback = '<script src="https://cdn.jsdelivr.net/npm/satellite.js@5.0.0/dist/satellite.min.js"></script>'

    markup = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      height: 100%;
      margin: 0;
      overflow: hidden;
      background: #03070c;
      color: #dce9f2;
      font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}
    #scene-container {{
      position: relative;
      width: 100%;
      height: 100%;
      border: 1px solid #1b3445;
      border-radius: 8px;
      overflow: hidden;
      background: radial-gradient(circle at 50% 42%, #123247 0, #07111a 42%, #03070c 100%);
    }}
    #scene {{
      width: 100%;
      height: 100%;
      display: block;
    }}
    #top, #readout, #legend {{
      position: absolute;
      z-index: 10;
      background: rgba(4, 15, 24, 0.88);
      border: 1px solid #1c526b;
      border-radius: 6px;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
      backdrop-filter: blur(4px);
    }}
    #top {{
      top: 12px;
      left: 12px;
      display: flex;
      gap: 6px;
      align-items: center;
      padding: 7px 9px;
    }}
    #readout {{
      left: 12px;
      bottom: 12px;
      padding: 9px 12px;
      font: 11px/1.45 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      color: #a8c6d5;
      white-space: pre;
    }}
    #legend {{
      right: 12px;
      top: 12px;
      padding: 6px 10px;
      font: 10px ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #8da3b3;
      letter-spacing: 0.5px;
      display: flex;
      gap: 12px;
      align-items: center;
    }}
    .dot {{
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      margin-right: 4px;
      vertical-align: middle;
    }}
    #status {{
      position: absolute;
      top: 56px;
      left: 14px;
      z-index: 10;
      color: #55c7ff;
      font: 11px ui-monospace, SFMono-Regular, Menlo, monospace;
      letter-spacing: 0.5px;
      text-shadow: 0 1px 4px #000;
    }}
    input, button {{
      font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace;
      border-radius: 4px;
      border: 1px solid #2b718e;
      background: #0b2432;
      color: #eaf8ff;
      padding: 5px 8px;
      outline: none;
    }}
    input {{
      width: 80px;
      text-align: center;
    }}
    input:focus {{
      border-color: #55c7ff;
      box-shadow: 0 0 5px rgba(85, 199, 255, 0.4);
    }}
    button {{
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    button:hover {{
      background: #15506d;
      border-color: #55c7ff;
    }}
    #controls-bottom {{
      position: absolute;
      right: 12px;
      bottom: 12px;
      z-index: 10;
      display: flex;
      gap: 6px;
    }}
  </style>
</head>
<body>
  <div id="scene-container">
    <canvas id="scene"></canvas>
    
    <div id="top">
      <input id="norad" inputmode="numeric" aria-label="NORAD catalog number" value="{initial_norad_str}">
      <button id="track" title="Fetch TLE and track satellite">TRACK</button>
      <input id="offset" inputmode="numeric" aria-label="Time offset in milliseconds" value="0" title="Clock calibration offset in milliseconds">
      <button id="apply-offset" title="Apply clock offset">OFFSET</button>
      <button id="frame" title="Frame satellite with KeepTrack default FOV">KEEPTRACK VIEW</button>
    </div>

    <div id="legend">
      <span><span class="dot" style="background:#55c7ff"></span>KEEPTRACK ORBIT</span>
      <span><span class="dot" style="background:#fff"></span>SATELLITE</span>
      <span><span class="dot" style="background:#4bbfff"></span>EARTH (GMST)</span>
    </div>

    <div id="status">Initializing KeepTrack SGP4 astrodynamics engine…</div>
    <div id="readout">Loading telemetry…</div>

    <div id="controls-bottom">
      <button id="btn-live">● LIVE</button>
      <button id="btn-pause">❚❚ PAUSE</button>
      <button id="btn-reset">RESET VIEW</button>
    </div>
  </div>

  <script>
    {assets["three_js"]}
  </script>
  {f'<script>{assets["satellite_js"]}</script>' if assets["satellite_js"] else satellite_cdn_fallback}
  <script>
    {assets["keeptrack_js"]}
  </script>
  <script>
    (() => {{
      const initialTle = {initial_tle_json};
      const earthTextureB64 = {earth_texture_js};
      const canvas = document.querySelector('#scene');
      const status = document.querySelector('#status');
      const readout = document.querySelector('#readout');
      const noradInput = document.querySelector('#norad');
      const offsetInput = document.querySelector('#offset');

      const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, alpha: true }});
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(42, 1, 0.001, 200);

      let yaw = 0.8, pitch = 0.42, distance = 4.2, dragging = false, lastX = 0, lastY = 0;
      let isLive = true, pausedTimeMs = Date.now();

      const setCamera = () => {{
        camera.position.set(
          distance * Math.cos(pitch) * Math.cos(yaw),
          distance * Math.sin(pitch),
          distance * Math.cos(pitch) * Math.sin(yaw)
        );
        camera.up.set(0, 1, 0);
        camera.lookAt(0, 0, 0);
      }};
      setCamera();

      // Lighting matching KeepTrack scene
      scene.add(new THREE.HemisphereLight(0x9fdfff, 0x06101a, 2.1));
      const keyLight = new THREE.DirectionalLight(0xc8edff, 2.4);
      keyLight.position.set(4, 3, 2);
      scene.add(keyLight);

      // Starfield background
      const starPositions = [];
      for (let i = 0; i < 1000; i += 1) {{
        const r = 18 + Math.random() * 36;
        const a = Math.random() * Math.PI * 2;
        const z = Math.random() * 2 - 1;
        const q = Math.sqrt(1 - z * z);
        starPositions.push(r * q * Math.cos(a), r * z, r * q * Math.sin(a));
      }}
      const starsGeo = new THREE.BufferGeometry();
      starsGeo.setAttribute('position', new THREE.Float32BufferAttribute(starPositions, 3));
      scene.add(new THREE.Points(starsGeo, new THREE.PointsMaterial({{ color: 0x7396a7, size: 0.025 }})));

      // TLE fetcher: goes through our own local /api/tle/<id> proxy, which
      // in turn calls the KeepTrack API (https://api.keeptrack.space)
      // server-side. KeepTrack requires an API key, so the browser must
      // never call it directly -- the proxy keeps that key server-side.
      async function customFetchTle(id, {{ signal }} = {{}}) {{
        if (initialTle && String(initialTle.noradId) === String(id) && initialTle.tle1 && initialTle.tle2) {{
          return initialTle;
        }}
        try {{
          const res = await fetch(`/api/tle/${{id}}`, {{ signal, headers: {{ Accept: 'application/json' }} }});
          if (res.ok) {{
            const data = await res.json();
            if (data && data.tle1 && data.tle2) {{
              return data;
            }}
          }}
          const errBody = await res.json().catch(() => ({{}}));
          throw new Error(errBody.error || `HTTP ${{res.status}}`);
        }} catch (err) {{
          if (err.name === 'AbortError') throw err;
          throw new Error(`Failed to fetch live TLE for NORAD ${{id}} via KeepTrack: ${{err.message}}`);
        }}
      }}

      // Instantiate KeepTrack Satellite Tracker
      const tracker = new KeepTrackSatelliteTracker.SatelliteTracker({{
        THREE,
        scene,
        camera,
        earthTextureUrl: earthTextureB64 || undefined,
        fetchTle: customFetchTle,
        onError: (err) => {{
          status.textContent = `Error: ${{err.message}}`;
          status.style.color = '#ff9aac';
        }},
      }});

      async function selectSatellite({{ frame = false }} = {{}}) {{
        const id = noradInput.value.trim();
        if (!id) return;
        status.textContent = `Fetching live KeepTrack TLE for NORAD ${{id}}…`;
        status.style.color = '#55c7ff';
        try {{
          const data = await tracker.updateSatellite(id);
          if (frame) tracker.frameSelectedWithKeepTrackDefaults();
          status.textContent = `${{data.name}} · NORAD ${{id}} · TLE verified · Live KeepTrack SGP4`;
          status.style.color = '#81e6a7';
        }} catch (error) {{
          if (error.name !== 'AbortError') {{
            status.textContent = error.message;
            status.style.color = '#ff9aac';
          }}
        }}
      }}

      // Interaction listeners
      document.querySelector('#track').onclick = () => selectSatellite({{ frame: true }});
      noradInput.addEventListener('keydown', (e) => {{
        if (e.key === 'Enter') selectSatellite({{ frame: true }});
      }});
      document.querySelector('#apply-offset').onclick = () => {{
        tracker.setTimeOffsetMs(Number(offsetInput.value || 0));
        status.textContent = `Clock calibrated by ${{tracker.timeOffsetMs}} ms`;
      }};
      document.querySelector('#frame').onclick = () => tracker.frameSelectedWithKeepTrackDefaults();

      document.querySelector('#btn-live').onclick = () => {{
        isLive = true;
        status.textContent = 'Live time propagation active';
      }};
      document.querySelector('#btn-pause').onclick = () => {{
        if (isLive) {{
          pausedTimeMs = Date.now() + tracker.timeOffsetMs;
          isLive = false;
          status.textContent = 'Propagation paused';
        }}
      }};
      document.querySelector('#btn-reset').onclick = () => {{
        yaw = 0.8; pitch = 0.42; distance = 4.2;
        setCamera();
      }};

      // Pointer Orbit Controls
      canvas.addEventListener('pointerdown', (e) => {{
        dragging = true;
        lastX = e.clientX;
        lastY = e.clientY;
        canvas.setPointerCapture(e.pointerId);
      }});
      canvas.addEventListener('pointermove', (e) => {{
        if (!dragging) return;
        yaw -= (e.clientX - lastX) * 0.008;
        pitch = Math.max(-1.45, Math.min(1.45, pitch - (e.clientY - lastY) * 0.008));
        lastX = e.clientX;
        lastY = e.clientY;
        setCamera();
      }});
      canvas.addEventListener('pointerup', () => {{ dragging = false; }});
      canvas.addEventListener('pointercancel', () => {{ dragging = false; }});
      canvas.addEventListener('wheel', (e) => {{
        e.preventDefault();
        distance = Math.max(1.08, Math.min(16, distance + e.deltaY * 0.006));
        setCamera();
      }}, {{ passive: false }});

      function resize() {{
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;
        if (canvas.width !== width || canvas.height !== height) {{
          renderer.setSize(width, height, false);
          camera.aspect = width / height;
          camera.updateProjectionMatrix();
        }}
      }}

      function render() {{
        requestAnimationFrame(render);
        resize();
        const simDate = isLive ? new Date(Date.now() + tracker.timeOffsetMs) : new Date(pausedTimeMs);
        const state = tracker.tick(simDate);
        if (state) {{
          const vTotal = Math.hypot(state.eciVelocityKmS.x, state.eciVelocityKmS.y, state.eciVelocityKmS.z);
          readout.textContent = `${{state.name}}  NORAD ${{state.noradId}}\nUTC  ${{state.timestamp.slice(0, 19).replace('T', ' ')}}\nLAT  ${{state.latitudeDeg.toFixed(3).padStart(7, ' ')}}°   LON ${{state.longitudeDeg.toFixed(3).padStart(8, ' ')}}°\nALT  ${{state.altitudeKm.toFixed(1).padStart(7, ' ')}} km   VEL ${{vTotal.toFixed(3)}} km/s\nFRAME TEME / KeepTrack ECI`;
        }}
        renderer.render(scene, camera);
      }}

      selectSatellite({{ frame: {'true' if initial_frame else 'false'} }});
      render();
    }})();
  </script>
</body>
</html>
"""
    components.html(markup, height=height, scrolling=False)
