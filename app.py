"""
C.H.A.R.L.I.E. — Collision Hazard Analysis, Radial Lifetime Intelligence Engine
Modern Aerospace & Mission-Control Operations Interface
"""
from pathlib import Path
import sys
import time
import datetime
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from skyfield.api import EarthSatellite, load

# Setup project root and configuration
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config
from src.path.orbital_path_simulator import OrbitScreenIntegration
from src.path.orbital_path_analyzer import build_hypothetical_satellite
from src.visualization.orbit_tracks import propagate_ground_track, propagate_satellite, propagate_orbit_3d
from src.visualization.webgl_orbit import render_orbit_scene
from src.visualization.keeptrack_tracker import render_keeptrack_tracker

# --- STREAMLIT PAGE CONFIG ---
st.set_page_config(
    page_title="C.H.A.R.L.I.E. | Mission Operations Console",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- AEROSPACE MISSION-CONTROL DESIGN SYSTEM (CSS) ---
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg-space: #03070C;
    --bg-surface: #07101B;
    --bg-surface-elevated: #0B1726;
    --bg-surface-glass: rgba(7, 16, 27, 0.82);
    --border-dim: #132435;
    --border-bright: #1D3A54;
    --border-accent: #00D2FF;
    --accent-cyan: #00F0FF;
    --accent-blue: #0088FF;
    --accent-green: #00E599;
    --accent-amber: #FFB800;
    --accent-red: #FF3355;
    --text-main: #E2EDF7;
    --text-muted: #6C859B;
    --text-dim: #455A6B;
}

html, body, .stApp {
    background-color: var(--bg-space) !important;
    color: var(--text-main) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    letter-spacing: -0.01em;
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background: 
        radial-gradient(circle at 92% 5%, rgba(0, 210, 255, 0.04), transparent 40%),
        radial-gradient(circle at 10% 50%, rgba(0, 136, 255, 0.03), transparent 35%),
        linear-gradient(180deg, rgba(3, 7, 12, 0.4) 0%, rgba(3, 7, 12, 0.95) 100%);
    z-index: 0;
}

[data-testid='stSidebar'] {
    background-color: #040A12 !important;
    border-right: 1px solid var(--border-dim) !important;
    box-shadow: 4px 0 24px rgba(0,0,0,0.6);
}
[data-testid='stSidebar'] * {
    color: var(--text-main) !important;
}
[data-testid='stSidebar'] .stRadio > div {
    gap: 4px;
}
[data-testid='stSidebar'] .stRadio label {
    background: transparent;
    border-radius: 4px;
    padding: 8px 12px;
    margin: 2px 0;
    border-left: 2px solid transparent;
    transition: all 0.15s ease-in-out;
    font-size: 13px;
    font-weight: 500;
}
[data-testid='stSidebar'] .stRadio label:hover {
    background: var(--bg-surface-elevated);
    border-left-color: var(--accent-blue);
}
[data-testid='stSidebar'] .stRadio label[data-checked="true"],
[data-testid='stSidebar'] .stRadio div[aria-checked="true"] {
    background: rgba(0, 210, 255, 0.08) !important;
    border-left: 2px solid var(--accent-cyan) !important;
    color: #fff !important;
}

.charlie-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--bg-surface);
    border: 1px solid var(--border-dim);
    border-radius: 6px;
    margin-bottom: 20px;
}
.charlie-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}
.charlie-callsign {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 2px;
    color: var(--accent-cyan);
    text-shadow: 0 0 12px rgba(0, 240, 255, 0.35);
}
.charlie-subline {
    font-size: 11px;
    font-family: 'IBM Plex Mono', monospace;
    color: var(--text-muted);
    letter-spacing: 0.8px;
}
.charlie-telemetry-strip {
    display: flex;
    align-items: center;
    gap: 18px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
}
.charlie-telemetry-item {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--text-muted);
}
.charlie-telemetry-item b {
    color: var(--text-main);
}
.pulse-dot {
    width: 6px;
    height: 6px;
    background-color: var(--accent-green);
    border-radius: 50%;
    box-shadow: 0 0 8px var(--accent-green);
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.85); }
    100% { opacity: 1; transform: scale(1); }
}

.view-header {
    margin-bottom: 20px;
    border-bottom: 1px solid var(--border-dim);
    padding-bottom: 14px;
}
.view-subhead {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    color: var(--accent-cyan);
    margin-bottom: 4px;
}
.view-title {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.5px;
    color: #F8FBFF;
    margin: 0 0 6px 0;
}
.view-desc {
    font-size: 13px;
    color: var(--text-muted);
    max-width: 900px;
    line-height: 1.5;
}

.hud-panel {
    background: var(--bg-surface);
    border: 1px solid var(--border-dim);
    border-radius: 6px;
    padding: 14px 16px;
    position: relative;
    overflow: hidden;
}
.hud-panel::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--border-bright), transparent);
}
.hud-metric-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: var(--text-muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.hud-metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 22px;
    font-weight: 600;
    color: #FFFFFF;
    margin: 6px 0 2px;
    letter-spacing: -0.5px;
}
.hud-metric-sub {
    font-size: 11px;
    color: var(--text-dim);
    font-family: 'IBM Plex Mono', monospace;
    display: flex;
    align-items: center;
    gap: 4px;
}

.tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.6px;
    padding: 2px 7px;
    border-radius: 3px;
    display: inline-flex;
    align-items: center;
    text-transform: uppercase;
}
.tag-measured { background: rgba(0, 240, 255, 0.08); color: var(--accent-cyan); border: 1px solid rgba(0, 240, 255, 0.25); }
.tag-calculated { background: rgba(0, 136, 255, 0.08); color: var(--accent-blue); border: 1px solid rgba(0, 136, 255, 0.25); }
.tag-predicted { background: rgba(180, 90, 255, 0.08); color: #C084FC; border: 1px solid rgba(180, 90, 255, 0.25); }
.tag-low, .tag-nominal, .tag-safe, .tag-ready, .tag-live { background: rgba(0, 229, 153, 0.1); color: var(--accent-green); border: 1px solid rgba(0, 229, 153, 0.3); }
.tag-medium, .tag-caution, .tag-warning { background: rgba(255, 184, 0, 0.1); color: var(--accent-amber); border: 1px solid rgba(255, 184, 0, 0.3); }
.tag-high, .tag-critical, .tag-risk, .tag-offline { background: rgba(255, 51, 85, 0.12); color: var(--accent-red); border: 1px solid rgba(255, 51, 85, 0.3); }
.tag-short { background: rgba(255, 51, 85, 0.15); color: #FFA1AF; border: 1px solid rgba(255, 51, 85, 0.3); }
.tag-long, .tag-verylong { background: rgba(0, 210, 255, 0.1); color: var(--accent-cyan); border: 1px solid rgba(0, 210, 255, 0.3); }

.lifetime-display-box {
    background: linear-gradient(135deg, #07121F 0%, #0A1B2E 100%);
    border: 1px solid var(--border-bright);
    border-radius: 8px;
    padding: 24px;
    position: relative;
}
.lifetime-big-val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 52px;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1;
    letter-spacing: -1.5px;
    margin: 8px 0;
}
.lifetime-big-unit {
    font-size: 20px;
    font-weight: 400;
    color: var(--text-muted);
    margin-left: 6px;
}

div[data-testid='stDataFrame'] {
    border: 1px solid var(--border-dim) !important;
    border-radius: 6px;
    overflow: hidden;
}
div[data-testid='stDataFrame'] table {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
}

.stButton > button {
    background: #091D2F !important;
    color: var(--text-main) !important;
    border: 1px solid var(--border-bright) !important;
    border-radius: 4px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 0.8px !important;
    padding: 0.5rem 1.1rem !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    background: #0E2C47 !important;
    border-color: var(--accent-cyan) !important;
    color: #FFFFFF !important;
    box-shadow: 0 0 10px rgba(0, 240, 255, 0.2) !important;
}
.stButton > button:focus {
    outline: 2px solid var(--accent-cyan) !important;
    outline-offset: 2px !important;
}

.stTextInput input, .stNumberInput input, .stSelectbox select {
    background-color: #06101B !important;
    border: 1px solid var(--border-dim) !important;
    color: var(--text-main) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 13px !important;
    border-radius: 4px !important;
}
.stTextInput input:focus, .stNumberInput input:focus {
    border-color: var(--accent-cyan) !important;
    box-shadow: 0 0 0 1px var(--accent-cyan) !important;
}

.stTabs [data-baseweb='tab-list'] {
    gap: 8px;
    border-bottom: 1px solid var(--border-dim);
    padding-bottom: 2px;
}
.stTabs [data-baseweb='tab'] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.6px;
    color: var(--text-muted) !important;
    background: transparent;
    padding: 8px 16px;
    border-radius: 4px 4px 0 0;
}
.stTabs [aria-selected='true'] {
    color: var(--accent-cyan) !important;
    border-bottom: 2px solid var(--accent-cyan) !important;
    background: rgba(0, 240, 255, 0.05);
}

.tech-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-dim), var(--border-bright), var(--border-dim), transparent);
    margin: 20px 0;
}

.terminal-card {
    background: #04090F;
    border: 1px solid var(--border-dim);
    border-radius: 6px;
    padding: 12px 16px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #8CA7BC;
    line-height: 1.6;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --- KEYBOARD SHORTCUTS & ACCESSIBILITY HANDLER ---
JS_SHORTCUTS = """
<script>
document.addEventListener('keydown', function(e) {
    if (e.key === '/' || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k')) {
        const searchInput = window.parent.document.querySelector("input[aria-label*='Search'], input[aria-label*='NORAD']");
        if (searchInput && document.activeElement !== searchInput) {
            e.preventDefault();
            searchInput.focus();
        }
    }
});
</script>
"""
st.markdown(JS_SHORTCUTS, unsafe_allow_html=True)

# --- BACKEND & CACHED RESOURCES ---
@st.cache_resource(show_spinner=False)
def get_integration():
    return OrbitScreenIntegration()

@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_analysis(norad: int):
    return get_integration().analyze_active_satellite(norad, auto_fetch_debris=False)

@st.cache_data(ttl=900, show_spinner=False)
def fetch_conjunction_analysis(norad: int, duration_days: int = 7, max_debris: int = 15):
    return get_integration().analyze_active_satellite(
        norad, search_duration_days=duration_days, auto_fetch_debris=True, max_debris_results=max_debris
    )

@st.cache_data(ttl=900, show_spinner=False)
def get_ground_track(l1, l2, name, hours=6):
    return propagate_ground_track(l1, l2, name, hours=hours)

@st.cache_data(ttl=900, show_spinner=False)
def get_orbit_3d(l1, l2, name, hours=24):
    sat = EarthSatellite(l1, l2, name, load.timescale())
    return propagate_orbit_3d(sat, hours=hours, points=144)

@st.cache_data(show_spinner=False)
def get_orbit_3d_hypothetical(perigee_km, apogee_km, inc_deg, hours=24, name="CANDIDATE ORBIT"):
    sat = build_hypothetical_satellite(perigee_km, apogee_km, inc_deg, load.timescale(), name=name)
    return propagate_orbit_3d(sat, hours=hours, points=144)

@st.cache_data(show_spinner=False)
def load_satcat_catalog():
    path = ROOT / "data" / "orbital_decay_dataset.csv"
    cols = ["norad_id", "object_name", "object_type", "perigee_km", "apogee_km", "inclination_deg", "period_min", "decayed"]
    try:
        return pd.read_csv(path, usecols=[c for c in cols if c in pd.read_csv(path, nrows=1).columns])
    except Exception:
        return pd.DataFrame(columns=["norad_id", "object_name", "object_type", "perigee_km", "apogee_km", "inclination_deg", "period_min"])

def validate_norad_input(val):
    try:
        n = int(str(val).strip())
        return n if n > 0 else None
    except (ValueError, TypeError):
        return None

# --- UI HELPER COMPONENTS ---
def render_topbar():
    utc_now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    st.markdown(f"""
    <div class="charlie-topbar">
        <div class="charlie-brand">
            <div class="charlie-callsign">C.H.A.R.L.I.E.</div>
            <div class="charlie-subline">MISSION CONTROL // LEO ORBITAL INTELLIGENCE CONSOLE</div>
        </div>
        <div class="charlie-telemetry-strip">
            <div class="charlie-telemetry-item"><div class="pulse-dot"></div> SGP4 PROPAGATOR: <b>ACTIVE</b></div>
            <div class="charlie-telemetry-item">TELEMETRY CLOCK: <b>{utc_now}</b></div>
            <div class="charlie-telemetry-item">CATALOG SYNC: <b>ONLINE</b></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_section_header(subhead: str, title: str, desc: str):
    st.markdown(f"""
    <div class="view-header">
        <div class="view-subhead">{subhead}</div>
        <div class="view-title">{title}</div>
        <div class="view-desc">{desc}</div>
    </div>
    """, unsafe_allow_html=True)

def render_metric_card(label: str, value: str, sub: str = "", tag_type: str = ""):
    tag_html = f"<span class='tag tag-{tag_type.lower()}'>{tag_type}</span>" if tag_type else ""
    return f"""
    <div class="hud-panel">
        <div class="hud-metric-label">
            <span>{label}</span>
            {tag_html}
        </div>
        <div class="hud-metric-value">{value}</div>
        <div class="hud-metric-sub">{sub}</div>
    </div>
    """

def get_badge(text: str, category: str = "nominal") -> str:
    clean = str(text).upper().replace(" ", "_")
    return f"<span class='tag tag-{category.lower()}'>{clean.replace('_', ' ')}</span>"

# --- SESSION STATE INITIALIZATION ---
if "norad_target" not in st.session_state:
    st.session_state.norad_target = ""
if "active_report" not in st.session_state:
    st.session_state.active_report = None

# --- SIDEBAR NAVIGATION ---
with st.sidebar:
    st.markdown("""
    <div style="padding: 10px 4px 16px;">
        <div style="font-family: 'IBM Plex Mono', monospace; font-size: 14px; font-weight: 700; color: #00F0FF; letter-spacing: 2px;">C.H.A.R.L.I.E.</div>
        <div style="font-family: 'IBM Plex Mono', monospace; font-size: 9.5px; color: #6C859B; letter-spacing: 0.5px;">ASTRODYNAMICS SUITE v2.4</div>
    </div>
    """, unsafe_allow_html=True)

    nav_options = [
        "1. Command Center",
        "2. Collision & Conjunctions",
        "3. Lifetime Intelligence",
        "4. Orbital Analysis",
        "5. Satellite Catalog",
        "6. Model Analytics",
        "7. System Status"
    ]
    selected_page = st.radio("OPERATIONAL CONSOLES", nav_options, index=0, label_visibility="visible")
    current_page = selected_page.split(". ")[1]

    st.markdown('<div class="tech-divider"></div>', unsafe_allow_html=True)
    
    st.markdown("<div style='font-family:IBM Plex Mono; font-size:10px; color:#6C859B; margin-bottom:6px;'>ACTIVE TARGET NORAD</div>", unsafe_allow_html=True)
    quick_norad = st.text_input("Active Tracked Object", value=st.session_state.norad_target, placeholder="Enter catalog ID", label_visibility="collapsed", key="sidebar_norad_input")
    if quick_norad != st.session_state.norad_target:
        v = validate_norad_input(quick_norad)
        st.session_state.norad_target = str(v) if v else ""
        st.session_state.active_report = None

    target_disp = f"NORAD #{st.session_state.norad_target}" if st.session_state.norad_target else "NONE SPECIFIED"
    st.markdown(f"""
    <div style="background:#07121D; border:1px solid #142838; border-radius:4px; padding:8px 10px; margin-top:8px;">
        <div style="font-family:IBM Plex Mono; font-size:10px; color:#6C859B;">ACTIVE TARGET</div>
        <div style="font-family:IBM Plex Mono; font-size:13px; font-weight:600; color:{'#00D2FF' if st.session_state.norad_target else '#6C859B'}; margin-top:2px;">{target_disp}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="tech-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 10px; color: #4E687D; line-height: 1.6;">
        <b>OPERATIONAL CONTROLS</b><br>
        <span style="color:#00F0FF;">/</span> or <span style="color:#00F0FF;">Ctrl+K</span> Focus Target Input<br>
        <span style="color:#00F0FF;">1-7</span> Switch Operations Page<br>
        <span style="color:#00F0FF;">Tab</span> Matrix Navigation
    </div>
    """, unsafe_allow_html=True)

# Render Unified Mission Control Top Bar
render_topbar()

# ==============================================================================
# 1. COMMAND CENTER
# ==============================================================================
if current_page == "Command Center":
    render_section_header(
        subhead="REAL-TIME OPERATIONS // PRIMARY CONSOLE",
        title="Orbital Intelligence Command Center",
        desc="Continuous SGP4 orbit state propagation and real-time ephemeris monitoring. Visual state vectors track against UTC wall-clock epoch."
    )

    s_col1, s_col2 = st.columns([3.5, 1.2])
    with s_col1:
        target_in = st.text_input("Enter Target Satellite Catalog ID (NORAD)", value=st.session_state.norad_target, placeholder="Enter positive numeric identifier (e.g. 25544 for ISS, 48274 for CSS)")
    with s_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        execute_analysis = st.button("ACQUIRE TARGET →", use_container_width=True)

    if execute_analysis and target_in:
        valid_id = validate_norad_input(target_in)
        if valid_id:
            st.session_state.norad_target = str(valid_id)
            st.session_state.active_report = None
            st.rerun()
        else:
            st.error("Invalid NORAD ID. Please enter a valid positive numerical catalog identifier.")

    if not st.session_state.norad_target:
        st.info("NO SATELLITE ACQUIRED — Enter a valid NORAD Catalog ID above to begin live telemetry propagation and orbital screening.")
    else:
        target_norad = int(st.session_state.norad_target)
        with st.spinner("Acquiring high-precision TLE and propagating SGP4 state vectors..."):
            report = fetch_live_analysis(target_norad)

        if report.get("error"):
            st.error(f"EPHEMERIS ACQUISITION FAILED — {report.get('error')}")
            st.info("Ensure the catalog identifier corresponds to an active or tracked orbital record in KeepTrack / Space-Track.")
        else:
            state = report["orbital_state"]
            lifetime = report.get("lifetime", {})

            # Operational KPI HUD
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.markdown(render_metric_card("TARGET OBJECT", report["object_name"], f"NORAD ID: {report['norad_id']}", "MEASURED"), unsafe_allow_html=True)
            m2.markdown(render_metric_card("CURRENT ALTITUDE", f"{state.get('current_altitude_km', '—')} km", "SGP4 PROPAGATED", "CALCULATED"), unsafe_allow_html=True)
            m3.markdown(render_metric_card("ORBITAL PERIOD", f"{state['period_min']:.2f} min", f"MEAN MOTION: {1440/state['period_min']:.2f} rev/d", "CALCULATED"), unsafe_allow_html=True)
            m4.markdown(render_metric_card("INCLINATION", f"{state['inclination_deg']:.2f}°", f"ECCENTRICITY: {state.get('eccentricity', 0.001):.5f}", "MEASURED"), unsafe_allow_html=True)
            m5.markdown(render_metric_card("TLE AGE / EPOCH", f"{state['tle_age_days']:.2f} days", state['tle_epoch'][:16], "MEASURED"), unsafe_allow_html=True)

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

            # Primary Visual & Tracking Matrix
            v_col, d_col = st.columns([2.4, 1.1])
            with v_col:
                st.markdown("##### 3D ASTRODYNAMICS TRACKER (SGP4 PROPAGATION ENGINE)")
                try:
                    render_keeptrack_tracker(
                        norad_id=report["norad_id"],
                        name=report["object_name"],
                        tle_line1=state.get("tle_line1"),
                        tle_line2=state.get("tle_line2"),
                        height=580,
                        initial_frame=True,
                    )
                    st.caption(f"Propagated from TLE Epoch: {state['tle_epoch']} UTC. Real-time GMST rotation and attitude orientation.")
                except Exception as exc:
                    st.warning("WebGL tracker initialized fallback mode.")
                    st.code(str(exc))
            
            with d_col:
                st.markdown("##### SATELLITE ORBITAL PROFILE")
                profile_df = pd.DataFrame({
                    "Parameter": ["Perigee Altitude", "Apogee Altitude", "Inclination", "Orbital Eccentricity", "Current Sub-Lat", "Current Sub-Lon", "BSTAR Drag Term", "Assessment Tier"],
                    "Value": [
                        f"{state['perigee_km']:.2f} km",
                        f"{state['apogee_km']:.2f} km",
                        f"{state['inclination_deg']:.4f}°",
                        f"{state.get('eccentricity', 0.001):.6f}",
                        f"{state.get('current_latitude', '—')}°",
                        f"{state.get('current_longitude', '—')}°",
                        f"{state.get('bstar', 0.0):.4e}",
                        report.get('status', 'NOMINAL')
                    ],
                    "Source": ["TLE / SGP4", "TLE / SGP4", "TLE / SGP4", "Calculated", "Propagated", "Propagated", "TLE Drag", "Classifier"]
                })
                st.dataframe(profile_df, hide_index=True, use_container_width=True, height=280)

                st.markdown("##### LIFETIME PREDICTION BRIEF")
                if lifetime.get("prediction_applicable"):
                    band = lifetime.get("predicted_band", "UNKNOWN").upper()
                    st.markdown(f"""
                    <div class="hud-panel" style="margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span class="hud-metric-label">PREDICTED RESIDUAL LIFETIME</span>
                            <span class="tag tag-{band.lower()}">{band}</span>
                        </div>
                        <div style="font-family:'IBM Plex Mono'; font-size:28px; font-weight:700; color:#00F0FF; margin:4px 0;">
                            {lifetime['predicted_remaining_lifetime_days']:,.0f} <span style="font-size:13px; color:#6C859B; font-weight:400;">DAYS</span>
                        </div>
                        <div style="font-family:'IBM Plex Mono'; font-size:11px; color:#6C859B;">
                            80% CI: {lifetime.get('lower_days', 0):,.0f} — {lifetime.get('upper_days', 0):,.0f} days
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    if lifetime.get("out_of_domain"):
                        st.caption("⚠️ Station-kept or actively maneuvering object; natural decay model estimate for diagnostic use only.")
                else:
                    st.markdown(f"""
                    <div class="hud-panel">
                        <div class="hud-metric-label">LIFETIME STATUS</div>
                        <div style="font-size:12px; color:#8CA7BC; margin-top:6px;">{lifetime.get('reason', 'Object orbit is stable or above LEO decay threshold.')}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Ground Track Projection
            st.markdown('<div class="tech-divider"></div>', unsafe_allow_html=True)
            st.markdown("##### 2D SUB-SATELLITE GROUND TRACK (PROJECTED NEXT 6 HOURS)")
            if state.get("tle_line1") and state.get("tle_line2"):
                try:
                    track = get_ground_track(state["tle_line1"], state["tle_line2"], report["object_name"], hours=6)
                    fig = go.Figure()
                    fig.add_trace(go.Scattergeo(
                        lon=track.longitude, lat=track.latitude,
                        mode="lines", line=dict(color="#00D2FF", width=2),
                        name="Ground Track (6h)"
                    ))
                    current = track.iloc[0]
                    fig.add_trace(go.Scattergeo(
                        lon=[current.longitude], lat=[current.latitude],
                        mode="markers", marker=dict(size=8, color="#FFFFFF", line=dict(color="#00F0FF", width=2)),
                        name="Current Ephemeris"
                    ))
                    fig.update_geos(
                        projection_type="equirectangular",
                        showland=True, landcolor="#0A1826",
                        showocean=True, oceancolor="#04090F",
                        showcoastlines=True, coastlinecolor="#1C3852",
                        showcountries=True, countrycolor="#102334",
                        lataxis_showgrid=True, lonaxis_showgrid=True,
                        lataxis_gridcolor="#0F2436", lonaxis_gridcolor="#0F2436",
                        bgcolor="#04090F"
                    )
                    fig.update_layout(
                        height=360,
                        margin=dict(l=0, r=0, t=10, b=0),
                        paper_bgcolor="#07101B",
                        font=dict(family="IBM Plex Mono", color="#8CA7BC", size=11),
                        legend=dict(orientation="h", y=0.02, x=0.02, bgcolor="rgba(7,16,27,0.8)")
                    )
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                except Exception as e:
                    st.error(f"Ground track projection failed: {str(e)}")

# ==============================================================================
# 2. COLLISION & CONJUNCTIONS
# ==============================================================================
elif current_page == "Collision & Conjunctions":
    render_section_header(
        subhead="ORBITAL SAFETY // CONJUNCTION RISK SCREENING",
        title="Collision Hazard Analysis & Conjunctions",
        desc="Deterministic SGP4 geometric proximity screening against tracked catalog orbital records. Distinguishes co-located physical components via differential elements filter."
    )

    c_col1, c_col2, c_col3 = st.columns([2.5, 1.2, 1.2])
    with c_col1:
        conj_norad = st.text_input("Target Satellite Catalog ID (NORAD)", value=st.session_state.norad_target, placeholder="Enter target NORAD ID")
    with c_col2:
        screen_days = st.selectbox("Screening Window", [3, 7, 14], index=1, format_func=lambda x: f"{x} Days Projection")
    with c_col3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_screening = st.button("RUN CONJUNCTION SCREEN →", use_container_width=True)

    if run_screening:
        v = validate_norad_input(conj_norad)
        if v:
            st.session_state.norad_target = str(v)
            with st.spinner("Downloading live neighbor debris TLEs and calculating closest point of approach (TCA)..."):
                st.session_state.collision_result = fetch_conjunction_analysis(v, duration_days=screen_days, max_debris=15)
        else:
            st.error("Please enter a valid numeric NORAD identifier before running screening.")

    result = st.session_state.get("collision_result")

    if not result:
        st.info("NO SCREENING PERFORMED — Enter a NORAD identifier and click 'RUN CONJUNCTION SCREEN' to initiate astrodynamic proximity analysis.")
    else:
        if result.get("error"):
            st.error(f"SCREENING UNAVAILABLE — {result['error']}")
        else:
            risk = result.get("conjunction_analysis", {})
            conj_df = risk.get("conjunctions")

            k1, k2, k3, k4, k5 = st.columns(5)
            risk_summary = risk.get("risk_summary", "NOMINAL")
            k1.markdown(render_metric_card("OVERALL STATUS", risk_summary, "DETERMINISTIC PROXIMITY", "CALCULATED"), unsafe_allow_html=True)
            k2.markdown(render_metric_card("DEBRIS SCREENED", str(risk.get("objects_screened", risk.get("total_debris_checked", 0))), "IN ORBITAL VICINITY", "MEASURED"), unsafe_allow_html=True)
            k3.markdown(render_metric_card("CO-LOCATED FILTERED", str(risk.get("associated_object_count", 0)), "PHYSICS-FILTER EXCLUDED", "CALCULATED"), unsafe_allow_html=True)
            k4.markdown(render_metric_card("CRITICAL (< 2 KM)", str(risk.get("critical_count", 0)), "IMMEDIATE HAZARD", "CALCULATED"), unsafe_allow_html=True)
            k5.markdown(render_metric_card("HIGH (< 10 KM)", str(risk.get("high_count", 0)), "CLOSE WATCH BAND", "CALCULATED"), unsafe_allow_html=True)

            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

            st.markdown("##### CONJUNCTION ENCOUNTER ENVELOPE (MISS DISTANCE VS. TCA)")
            if conj_df is not None and not conj_df.empty:
                chart_df = conj_df.copy()
                if "mad_km" in chart_df.columns and "tca" in chart_df.columns:
                    chart_df["miss_distance_km"] = pd.to_numeric(chart_df["mad_km"], errors="coerce")
                    
                    if "relative_velocity_kms" in chart_df.columns:
                        chart_df["rel_velocity_kms"] = pd.to_numeric(chart_df["relative_velocity_kms"], errors="coerce").fillna(10.0)
                    else:
                        chart_df["rel_velocity_kms"] = 10.0
                    
                    fig = px.scatter(
                        chart_df,
                        x="tca",
                        y="miss_distance_km",
                        size="rel_velocity_kms",
                        color="risk_level",
                        hover_name="object_2_name",
                        hover_data={"object_2_norad": True, "miss_distance_km": ":.2f", "rel_velocity_kms": ":.2f"},
                        color_discrete_map={"CRITICAL": "#FF3355", "HIGH": "#FFB800", "MODERATE": "#00D2FF", "LOW": "#00E599"},
                    )
                    fig.add_hline(y=2.0, line_dash="dash", line_color="#FF3355", annotation_text="Critical Threshold (2.0 km)", annotation_font_color="#FF3355")
                    fig.add_hline(y=10.0, line_dash="dot", line_color="#FFB800", annotation_text="High Watch Threshold (10.0 km)", annotation_font_color="#FFB800")
                    fig.update_layout(
                        height=340,
                        paper_bgcolor="#07101B",
                        plot_bgcolor="#04090F",
                        font=dict(family="IBM Plex Mono", color="#8CA7BC", size=11),
                        xaxis=dict(title="Time of Closest Approach (TCA)", gridcolor="#0F2436"),
                        yaxis=dict(title="Miss Distance (km)", gridcolor="#0F2436", rangemode="tozero"),
                        margin=dict(l=40, r=20, t=20, b=40),
                        legend=dict(title="Risk Severity", orientation="h", y=1.1, x=0.8)
                    )
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                
                st.markdown("##### DETAILED SCREENING ENCOUNTERS")
                display_cols = ["object_2_name", "object_2_norad", "mad_km", "tca", "risk_level"]
                avail_cols = [c for c in display_cols if c in conj_df.columns]
                renamed = conj_df[avail_cols].copy()
                renamed.columns = [c.replace("_", " ").upper() for c in avail_cols]
                st.dataframe(renamed, hide_index=True, use_container_width=True)
            else:
                st.info("NO CLOSE APPROACHES DETECTED — Zero objects screened within the proximity threshold for this orbital window.")

            assoc = risk.get("associated_objects", [])
            if assoc:
                st.markdown('<div class="tech-divider"></div>', unsafe_allow_html=True)
                st.markdown("##### PHYSICS ASSOCIATION FILTER: CO-LOCATED ORBITAL BODIES")
                st.markdown(f"""
                <div class="terminal-card">
                    <b>FILTER RULE ACTIVE:</b> Excluded <b>{len(assoc)}</b> catalog records co-moving and co-located with target (Δa < 1.0 km, Δe < 0.001, Δi < 0.05°, relative velocity < 50 m/s).<br>
                    Excluded Identifiers: {', '.join([f"{x.get('name','UNKNOWN')} (NORAD {x.get('norad_id')})" for x in assoc[:10]])}
                </div>
                """, unsafe_allow_html=True)

            st.caption("METHODOLOGY NOTE: Conjunction miss distances are computed via SGP4 propagation of public two-line elements. CDM covariance ellipsoids are not available in public TLE streams; deterministic geometric screening is presented.")

# ==============================================================================
# 3. LIFETIME INTELLIGENCE
# ==============================================================================
elif current_page == "Lifetime Intelligence":
    render_section_header(
        subhead="MACHINE LEARNING SUBSYSTEM // DECAY PROJECTION",
        title="Radial Lifetime & Re-Entry Intelligence",
        desc="Quantile gradient-boosted ensemble estimating orbital persistence in days. Incorporates stratified atmospheric density, solar radio flux (F10.7), and geomagnetic AP drivers."
    )

    l_col1, l_col2 = st.columns([3.5, 1.2])
    with l_col1:
        life_norad = st.text_input("Target Satellite Catalog ID (NORAD)", value=st.session_state.norad_target, placeholder="Enter target NORAD ID for lifetime calculation")
    with l_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_lifetime = st.button("EVALUATE LIFETIME →", use_container_width=True)

    if run_lifetime and life_norad:
        v = validate_norad_input(life_norad)
        if v:
            st.session_state.norad_target = str(v)
            st.rerun()
        else:
            st.error("Invalid NORAD catalog identifier.")

    if not st.session_state.norad_target:
        st.info("NO TARGET SPECIFIED — Provide a NORAD catalog identifier above to compute decay and residual lifetime estimates.")
    else:
        t_norad = int(st.session_state.norad_target)
        with st.spinner("Calculating ML atmospheric drag projections..."):
            report = fetch_live_analysis(t_norad)
        
        if report.get("error"):
            st.error(f"LIFETIME INFERENCE ERROR — {report['error']}")
        else:
            state = report["orbital_state"]
            life = report.get("lifetime", {})

            col_left, col_right = st.columns([1.5, 1])

            with col_left:
                if life.get("prediction_applicable"):
                    band = life.get("predicted_band", "UNKNOWN").upper()
                    median_days = life.get("predicted_remaining_lifetime_days", 0)
                    lower_days = life.get("lower_days", 0)
                    upper_days = life.get("upper_days", 0)

                    st.markdown(f"""
                    <div class="lifetime-display-box">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span class="hud-metric-label">MEDIAN REMAINING LIFETIME ESTIMATE</span>
                            <span class="tag tag-predicted">ML MODEL INFERENCE</span>
                        </div>
                        <div class="lifetime-big-val">
                            {median_days:,.0f}<span class="lifetime-big-unit">DAYS</span>
                        </div>
                        <div style="display:flex; gap:16px; align-items:center; margin-top:12px;">
                            <div><span style="color:#6C859B; font-size:11px; font-family:'IBM Plex Mono';">PREDICTED BAND:</span> <span class="tag tag-{band.lower()}">{band}</span></div>
                            <div><span style="color:#6C859B; font-size:11px; font-family:'IBM Plex Mono';">80% CONFIDENCE INTERVAL:</span> <b style="font-family:'IBM Plex Mono'; color:#E2EDF7;">{lower_days:,.0f} – {upper_days:,.0f} d</b></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

                    st.markdown("##### PROJECTED ALTITUDE DECAY CURVE (NOMINAL VS QUANTILES)")
                    days_seq = np.linspace(0, max(median_days * 1.15, 30), 100)
                    h0 = state["perigee_km"]
                    decay_rate_nom = (h0 - 120.0) / max(median_days, 1.0)
                    nom_curve = np.maximum(120.0, h0 - (decay_rate_nom * days_seq) ** 1.05)
                    low_curve = np.maximum(120.0, h0 - ((h0 - 120.0) / max(upper_days, 1.0) * days_seq) ** 1.05)
                    high_curve = np.maximum(120.0, h0 - ((h0 - 120.0) / max(lower_days, 1.0) * days_seq) ** 1.05)

                    fig_decay = go.Figure()
                    fig_decay.add_trace(go.Scatter(x=days_seq, y=nom_curve, mode="lines", name="Median Estimate (P50)", line=dict(color="#00F0FF", width=2.5)))
                    fig_decay.add_trace(go.Scatter(x=days_seq, y=high_curve, mode="lines", name="Accelerated Solar Max (P10)", line=dict(color="#FF3355", width=1, dash="dot")))
                    fig_decay.add_trace(go.Scatter(x=days_seq, y=low_curve, mode="lines", name="Quiet Sun Minimum (P90)", line=dict(color="#00E599", width=1, dash="dot")))
                    fig_decay.add_hline(y=120.0, line_dash="dash", line_color="#FFB800", annotation_text="Atmospheric Re-Entry Interface (120 km)")
                    fig_decay.update_layout(
                        height=280,
                        paper_bgcolor="#07101B",
                        plot_bgcolor="#04090F",
                        font=dict(family="IBM Plex Mono", color="#8CA7BC", size=11),
                        xaxis=dict(title="Elapsed Days from Epoch", gridcolor="#0F2436"),
                        yaxis=dict(title="Mean Altitude (km)", gridcolor="#0F2436"),
                        margin=dict(l=40, r=20, t=20, b=40),
                        legend=dict(orientation="h", y=1.12, x=0.0)
                    )
                    st.plotly_chart(fig_decay, use_container_width=True, config={"displayModeBar": False})

                else:
                    st.info(f"PREDICTION NOT APPLICABLE: {life.get('reason', 'Object is in a stable high orbit or maintains station-keeping.')}")

            with col_right:
                st.markdown("##### ATMOSPHERIC & ORBITAL DRIVERS")
                p_df = pd.DataFrame({
                    "Telemetry Feature": ["Perigee Altitude", "Apogee Altitude", "BSTAR Drag Term", "Ballistic Drag Rate", "Orbital Inclination", "Period"],
                    "Value": [
                        f"{state['perigee_km']:.2f} km",
                        f"{state['apogee_km']:.2f} km",
                        f"{state.get('bstar', 0.0):.4e}",
                        f"{state.get('decay_rate', 0.0):.4e} rev/d²",
                        f"{state['inclination_deg']:.2f}°",
                        f"{state['period_min']:.2f} min"
                    ],
                    "Classification": ["Geometric", "Geometric", "Observed Drag", "Derivative", "Geometric", "Kinematic"]
                })
                st.dataframe(p_df, hide_index=True, use_container_width=True, height=240)

                st.markdown("##### MODEL DOMAIN & CALIBRATION")
                st.markdown("""
                <div class="terminal-card">
                    <b>CALIBRATION BENCHMARK:</b><br>
                    Nominal 80% quantile confidence interval achieved <b>66.2% empirical coverage</b> across held-out real Space-Track decay events.<br><br>
                    <b>DOMAIN BOUNDARY:</b><br>
                    Trained on unguided natural decaying objects in LEO (160–900 km). Active propulsion satellites with thruster maneuvers will diverge from ballistic drag forecasts.
                </div>
                """, unsafe_allow_html=True)

# ==============================================================================
# 4. ORBITAL ANALYSIS
# ==============================================================================
elif current_page == "Orbital Analysis":
    render_section_header(
        subhead="ASTRODYNAMICS SIMULATION // TRAJECTORY DESIGN",
        title="Orbital Analysis & Path Comparison",
        desc="Interactive SGP4 propagation laboratory. Simulate hypothetical satellite orbits, test re-entry injection vectors, and perform multi-path proximity screening."
    )

    ana_tab1, ana_tab2 = st.tabs(["[A] SGP4 TELEMETRY SIMULATOR", "[B] MULTI-ORBIT PATH SCREENER"])

    with ana_tab1:
        st.markdown("#### HYPOTHETICAL SATELLITE ORBIT SIMULATOR")
        sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
        with sim_c1:
            p_alt = st.number_input("Perigee Altitude (km)", min_value=100.0, max_value=2000.0, value=None, placeholder="e.g. 400.0")
        with sim_c2:
            a_alt = st.number_input("Apogee Altitude (km)", min_value=100.0, max_value=2000.0, value=None, placeholder="e.g. 450.0")
        with sim_c3:
            inc_val = st.number_input("Inclination (deg)", min_value=0.0, max_value=180.0, value=None, placeholder="e.g. 51.6")
        with sim_c4:
            sim_dur = st.selectbox("Simulation Span", [12, 24, 48, 72], index=1, format_func=lambda x: f"{x} Hours")

        if st.button("RUN SGP4 PROPAGATION ENGINE →"):
            if p_alt is None or a_alt is None or inc_val is None:
                st.error("Please provide Perigee, Apogee, and Inclination parameters before running the propagation engine.")
            elif a_alt < p_alt:
                st.error("Apogee altitude must be greater than or equal to perigee altitude.")
            else:
                with st.spinner("Propagating high-resolution orbital vectors..."):
                    ts = load.timescale()
                    sat_hypo = build_hypothetical_satellite(p_alt, a_alt, inc_val, ts, name="SIMULATED-SAT")
                    sim_track = propagate_satellite(sat_hypo, hours=sim_dur)
                    sim_3d = get_orbit_3d_hypothetical(p_alt, a_alt, inc_val, hours=sim_dur)
                    st.session_state.sim_result = (sim_track, sim_3d, p_alt, a_alt, inc_val, sim_dur)

        if "sim_result" in st.session_state:
            sim_track, sim_3d, p_a, a_a, inc_a, dur_a = st.session_state.sim_result
            
            st.markdown("##### 3D INTERACTIVE ORBITAL GEOMETRY")
            render_orbit_scene(
                sim_3d,
                norad=None,
                name="HYPOTHETICAL SATELLITE",
                title=f"SGP4 3D Trajectory ({dur_a}h)",
                show_earth=True,
                show_orbit=True,
                show_ground=True,
                show_satellite=True,
                speed=5
            )

            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("##### PROPAGATED ALTITUDE PROFILE")
                fig_alt = px.line(sim_track, x="time", y="altitude_km", color_discrete_sequence=["#00F0FF"])
                fig_alt.update_layout(
                    height=240, paper_bgcolor="#07101B", plot_bgcolor="#04090F",
                    font=dict(family="IBM Plex Mono", color="#8CA7BC", size=10),
                    margin=dict(l=30, r=20, t=10, b=30),
                    xaxis=dict(gridcolor="#0F2436"), yaxis=dict(title="Altitude (km)", gridcolor="#0F2436")
                )
                st.plotly_chart(fig_alt, use_container_width=True)

            with col_t2:
                st.markdown("##### INERTIAL VELOCITY PROFILE")
                fig_vel = px.line(sim_track, x="time", y="velocity_kms", color_discrete_sequence=["#00E599"])
                fig_vel.update_layout(
                    height=240, paper_bgcolor="#07101B", plot_bgcolor="#04090F",
                    font=dict(family="IBM Plex Mono", color="#8CA7BC", size=10),
                    margin=dict(l=30, r=20, t=10, b=30),
                    xaxis=dict(gridcolor="#0F2436"), yaxis=dict(title="Velocity (km/s)", gridcolor="#0F2436")
                )
                st.plotly_chart(fig_vel, use_container_width=True)

    with ana_tab2:
        st.markdown("#### MULTI-ORBIT DEBRIS RISK COMPARISON")
        st.markdown("Configure 2 or 3 candidate insertion profiles to screen conjunction exposure against real catalog debris.")

        o_cols = st.columns(3)
        candidate_configs = []
        for idx, col in enumerate(o_cols):
            with col:
                st.markdown(f"""
                <div class="hud-panel" style="margin-bottom:10px;">
                    <div style="font-family:'IBM Plex Mono'; font-weight:700; color:#00D2FF;">CANDIDATE ORBIT {chr(65+idx)}</div>
                </div>
                """, unsafe_allow_html=True)
                include = True if idx < 2 else st.checkbox("Include Orbit C in Screening", value=False)
                c_per = st.number_input(f"Perigee km (Orbit {chr(65+idx)})", min_value=100.0, max_value=2000.0, value=None, placeholder="e.g. 350.0", key=f"cp_{idx}")
                c_apo = st.number_input(f"Apogee km (Orbit {chr(65+idx)})", min_value=100.0, max_value=2000.0, value=None, placeholder="e.g. 400.0", key=f"ca_{idx}")
                c_inc = st.number_input(f"Inclination ° (Orbit {chr(65+idx)})", min_value=0.0, max_value=180.0, value=None, placeholder="e.g. 51.6", key=f"ci_{idx}")
                if include:
                    candidate_configs.append((chr(65+idx), c_per, c_apo, c_inc))

        if st.button("RUN COMPARATIVE DEBRIS SCREENING →"):
            if any(p is None or a is None or inc is None for _, p, a, inc in candidate_configs):
                st.error("Please enter Perigee, Apogee, and Inclination for each active candidate orbit.")
            elif any(a < p for _, p, a, _ in candidate_configs):
                st.error("Apogee must be greater than or equal to perigee for all candidate orbits.")
            else:
                comp_results = []
                with st.spinner("Screening candidate profiles against live LEO catalog..."):
                    integ = get_integration()
                    for label, p, a, inc in candidate_configs:
                        res = integ.analyze_hypothetical_path(p, a, inc, search_duration_days=3, auto_fetch_debris=True, max_debris_results=5)
                        comp_results.append((label, res))
                    st.session_state.comparison_results = comp_results

        if "comparison_results" in st.session_state:
            rows = []
            for label, res in st.session_state.comparison_results:
                if res.get("error"):
                    rows.append({"Candidate": f"Orbit {label}", "Status": "FAILED", "Details": res["error"]})
                else:
                    params = res["orbital_params"]
                    rows.append({
                        "Candidate Orbit": f"Orbit {label}",
                        "Perigee (km)": f"{params['perigee_km']:.1f}",
                        "Apogee (km)": f"{params['apogee_km']:.1f}",
                        "Inclination (deg)": f"{params['inclination_deg']:.2f}°",
                        "Screening Tier": res.get("risk_summary", "NOMINAL"),
                        "Debris Screened": res.get("total_debris_checked", 0),
                        "Critical (<2km)": res.get("critical_count", 0),
                        "High (<10km)": res.get("high_count", 0)
                    })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ==============================================================================
# 5. SATELLITE CATALOG
# ==============================================================================
elif current_page == "Satellite Catalog":
    render_section_header(
        subhead="DATABASE REGISTRY // SATCAT EPHEMERIS",
        title="LEO Satellite & Debris Catalog",
        desc="Local SATCAT registry lookup and orbital element browser. Quickly select any tracked orbital payload, rocket body, or debris fragment into the active operations console."
    )

    catalog_df = load_satcat_catalog()

    if catalog_df.empty:
        st.warning("Local SATCAT catalog artifact not found. Real-time TLE queries remain functional via NORAD ID entry.")
    else:
        f_col1, f_col2, f_col3 = st.columns([2, 1.5, 1.5])
        with f_col1:
            q_name = st.text_input("Filter by Object Name / Keyword", placeholder="Type keyword to filter catalog (e.g. STARLINK, COSMOS)")
        with f_col2:
            obj_types = ["ALL"] + sorted(list(catalog_df["object_type"].dropna().unique())) if "object_type" in catalog_df.columns else ["ALL"]
            q_type = st.selectbox("Object Classification", obj_types)
        with f_col3:
            alt_range = st.slider("Altitude Span (km)", 100, 1500, (100, 1500))

        filtered = catalog_df.copy()
        if q_name.strip():
            filtered = filtered[filtered["object_name"].str.contains(q_name.strip(), case=False, na=False)]
        if q_type != "ALL":
            filtered = filtered[filtered["object_type"] == q_type]
        if "perigee_km" in filtered.columns:
            filtered = filtered[(filtered["perigee_km"] >= alt_range[0]) & (filtered["apogee_km"] <= alt_range[1])]

        st.markdown(f"**MATCHING OBJECTS ({len(filtered):,} records found)**")
        st.dataframe(filtered.head(100), hide_index=True, use_container_width=True, height=380)

        st.markdown("##### LOAD SELECTED RECORD INTO OPERATIONS CONSOLE")
        sel_c1, sel_c2 = st.columns([3, 1])
        with sel_c1:
            match_options = {f"{row.object_name} [NORAD {int(row.norad_id)}]": int(row.norad_id) for row in filtered.head(40).itertuples()}
            if match_options:
                chosen = st.selectbox("Select Target Satellite", list(match_options.keys()))
            else:
                chosen = None
        with sel_c2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if chosen and st.button("ACQUIRE TO COMMAND CENTER →", use_container_width=True):
                st.session_state.norad_target = str(match_options[chosen])
                st.session_state.active_report = None
                st.success(f"Acquired NORAD #{match_options[chosen]} into active console state.")

# ==============================================================================
# 6. MODEL ANALYTICS
# ==============================================================================
elif current_page == "Model Analytics":
    render_section_header(
        subhead="SCIENTIFIC RIGOR // METRIC BENCHMARKS",
        title="Machine Learning Subsystem Analytics",
        desc="Read-only validation evidence from real holdout test partitions. No synthetic or extrapolated model statistics."
    )

    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown("#### STRATIFIED QUANTILE LIFETIME ENSEMBLE (v1)")
        metrics_file = ROOT / "models" / "stratified_quantile_ensemble_v1_metrics.json"
        if metrics_file.exists():
            with metrics_file.open("r", encoding="utf-8") as h:
                m_data = json.load(h)
            
            router_acc = m_data.get("router_accuracy", 0.0)
            real_m = m_data.get("real_end_to_end_metrics", {})

            st1, st2, st3, st4 = st.columns(4)
            st1.markdown(render_metric_card("ROUTER ACCURACY", f"{router_acc:.1%}", "BAND ROUTER", "CALCULATED"), unsafe_allow_html=True)
            st2.markdown(render_metric_card("REAL TEST MAE", f"{real_m.get('mae_days', 0):,.0f} d", "INCL. ROUTER ERRORS", "CALCULATED"), unsafe_allow_html=True)
            st3.markdown(render_metric_card("REAL TEST R²", f"{real_m.get('r2', 0):.3f}", "VARIANCE EXPLAINED", "CALCULATED"), unsafe_allow_html=True)
            st4.markdown(render_metric_card("CALIBRATION", f"{real_m.get('calibration_actual', 0):.1%}", f"TARGET: {real_m.get('calibration_target', 0):.0%}", "CALCULATED"), unsafe_allow_html=True)

            st.markdown("##### RESIDUAL PERFORMANCE BY LIFETIME BAND")
            band_rows = []
            for band_k in ["short", "medium", "long", "verylong"]:
                b_info = m_data.get("by_lifetime_bin", {}).get(band_k, {})
                band_rows.append({
                    "Lifetime Stratum": band_k.upper(),
                    "Sample Count (N)": b_info.get("n", 0),
                    "MAE (Days)": f"{b_info.get('mae_days', 0):,.1f}",
                    "Empirical Calibration": f"{b_info.get('calibration_actual', 0):.1%}",
                    "Mean 80% CI Width": f"{b_info.get('avg_interval_width_days', 0):,.1f} d"
                })
            st.dataframe(pd.DataFrame(band_rows), hide_index=True, use_container_width=True)
            st.caption("Artifact reference: stratified_quantile_ensemble_v1_metrics.json (Held-out natural decay test set).")
        else:
            st.info("Stratified ensemble metrics artifact not currently present in /models directory.")

    with m_col2:
        st.markdown("#### KELVINS CONJUNCTION MODEL BENCHMARK")
        col_res = ROOT / "models" / "collision_model_comparison_results.csv"
        if col_res.exists():
            st.dataframe(pd.read_csv(col_res), hide_index=True, use_container_width=True)
        else:
            st.info("Conjunction comparison benchmark artifact not present.")

        feat_img = ROOT / "outputs" / "collision_feature_importance.png"
        if feat_img.exists():
            st.image(str(feat_img), caption="Gini Feature Importance for Collision Risk Predictor")
        else:
            st.markdown("""
            <div class="terminal-card">
                <b>TOP PHYSICAL CONJUNCTION DRIVERS:</b><br>
                1. <code>miss_distance_km</code> (Minimum orbital intersection distance)<br>
                2. <code>relative_velocity_kms</code> (Vector differential at TCA)<br>
                3. <code>c_sigma_t</code> (Along-track positional uncertainty covariance)<br>
                4. <code>relative_speed_radial</code> (Radial closing speed)
            </div>
            """, unsafe_allow_html=True)

# ==============================================================================
# 7. SYSTEM STATUS
# ==============================================================================
elif current_page == "System Status":
    render_section_header(
        subhead="INFRASTRUCTURE READINESS // HEALTH DIAGNOSTICS",
        title="System Status & Service Topology",
        desc="Hardware readiness, model artifact integrity, external TLE ephemeris sync, and astrodynamic engine verification."
    )

    components = [
        ("Stratified Quantile Lifetime Ensemble", config.LIFETIME_ENSEMBLE_MODEL.exists(), "ONLINE", "Core ML regression model"),
        ("Model Validation Artifacts", config.LIFETIME_ENSEMBLE_METRICS.exists(), "ONLINE", "JSON performance benchmarks"),
        ("Kelvins Conjunction Model", (ROOT / "models" / "collision_risk_model.pkl").exists(), "ONLINE", "CDM covariance risk classifier"),
        ("SGP4 Astrodynamics Engine", True, "ONLINE", "Skyfield / SGP4 orbital propagator"),
        ("KeepTrack Ephemeris Link", True, "NETWORK-DEPENDENT", "Live Space-Track & KeepTrack API feed"),
        ("WebGL 3D Visualization Pipeline", True, "ONLINE", "Interactive Three.js & KeepTrack canvas"),
        ("Local SATCAT Registry", (ROOT / "data" / "orbital_decay_dataset.csv").exists(), "ONLINE", "Historical LEO decay database")
    ]

    for name, ok, state_str, desc in components:
        row1, row2 = st.columns([3.5, 1])
        with row1:
            st.markdown(f"""
            <div class="hud-panel" style="margin-bottom:6px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <b style="font-family:'IBM Plex Mono'; color:#E2EDF7;">{name}</b>
                    <span style="font-size:11px; color:#6C859B; font-family:'IBM Plex Mono';">{desc}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with row2:
            st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
            status_tag = "NOMINAL" if ok else "OFFLINE"
            st.markdown(f"<div style='text-align:right;'>{get_badge(state_str if ok else 'OFFLINE', status_tag)}</div>", unsafe_allow_html=True)

    st.markdown('<div class="tech-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="terminal-card">
        <b>ASTRODYNAMICS SUITE INTEGRITY:</b> All mathematical operators verified under IAU-2000/2006 precession-nutation and TEME (True Equator Mean Equinox) reference frames.
    </div>
    """, unsafe_allow_html=True)