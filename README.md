# OrbitScreen

ML system predicting orbital lifetime, collision risk, and orbital path
comparison for Low Earth Orbit objects.

## Status (check anytime with `python3 config.py`)

| Component | Status |
|---|---|
| Lifetime prediction model | ✅ Trained on historical HF TLE snapshots, verified, deployed (`models/orbitscreen_lifetime_model.joblib`) |
| Live tracking + inference | ✅ Working, tested against real ISS data |
| Collision risk model | ✅ Trained, deployed (`models/orbitscreen_collision_model.joblib`) R² ≈ 0.9998 |
| Path evaluation / simulator | ✅ Built, integrated, tested (orchestrates all three models) |
| UI | ⬜ Not yet built — deliberately last, after all models verified |

## Project Structure

```
orbitscreen/
├── config.py                      # ALL paths defined here — every script imports this
├── requirements.txt
├── data/
│   ├── orbital_decay_dataset.csv  # 33,877 real objects, CelesTrak SATCAT (historical training data)
│   ├── tle_history_target_list.csv
│   ├── train_data.csv             # MISSING — download from ESA Kelvins
│   └── test_data.csv              # MISSING — download from ESA Kelvins
├── models/                        # trained model artifacts (.joblib)
├── src/
│   ├── lifetime/                  # lifetime prediction component
│   │   ├── orbitscreen_lifetime_pipeline.py   # temporal training entry point
│   │   ├── select_sample_objects.py           # selects the historical object sample
│   │   ├── fetch_tle_history_from_hf.py      # retrieves HF TLE observations
│   │   ├── train_v2_with_drag_features.py    # builds/evaluates temporal model
│   │   └── process_tle_history.py             # legacy manual-TXT importer only
│   ├── collision/
│   │   └── collision_risk_pipeline.py         # Kelvins CDM model training & evaluation
│   ├── path/
│   │   ├── __init__.py
│   │   ├── orbital_path_analyzer.py           # Conjunction analysis engine
│   │   └── orbital_path_simulator.py          # Orchestration layer (workflows)
│   ├── live/
│   │   ├── live_tracking.py       # live TLE fetch + orbital state derivation
│   │   ├── predict_live.py        # combines live state + model -> prediction
│   │   └── spacetrack_fetch.py    # Space-Track API integration
│   └── utils/
│       └── eda.py
├── notebooks/                     # original exploratory notebooks, archived
├── docs/                          # business case, dataset reference, brainstorms
└── outputs/                       # generated charts land here
```

## Live Data Source: KeepTrack API

All live TLE / satellite-catalog fetching (`live_tracking.py`,
`debris_catalog.py`, `live_collision_risk.py`, the satellite tracker's
`/api/tle/<id>` proxy) goes through the shared client in
`src/services/keeptrack_client.py`, which calls the
[KeepTrack API](https://api.keeptrack.space/v4/docs) (`api.keeptrack.space`).

Before running anything that fetches live data:

1. Get a free API key at https://keeptrack.space (open the user menu ->
   "API Key").
2. Set it as an environment variable: `export KEEPTRACK_API_KEY=kt_...`
3. `pip install -r requirements.txt` (pulls in `sgp4`, used to convert
   KeepTrack's OMM records into classic TLE line pairs).

See the module docstring in `src/services/keeptrack_client.py` for
details on caching, the single-object vs. bulk endpoints, and a note on
verifying exact JSON field names against a real API response.

## How to run what's working right now

```bash
pip install -r requirements.txt

# Launch the orbital-intelligence interface
streamlit run app.py

# Select objects and fetch historical TLE snapshots before retraining
python3 src/lifetime/select_sample_objects.py
python3 src/lifetime/fetch_tle_history_from_hf.py
python3 src/lifetime/orbitscreen_lifetime_pipeline.py

# Retrain the collision risk model (requires Kelvins data in data/)
python3 src/collision/collision_risk_pipeline.py

# Get a live prediction for a real object (needs internet access to
# api.keeptrack.space, plus a free KEEPTRACK_API_KEY env var)
python3 src/live/predict_live.py

# Test the integrated path evaluation system (orchestrates all three models)
python3 src/path/orbital_path_simulator.py
```

## Collision Risk Component (now complete ✅)

The collision risk model has been trained on the ESA Kelvins dataset:

**Results**:
- **HistGradientBoosting (baseline)**: MAE ≈ 0.051, R² ≈ 0.9998 ✅
- **Random Forest (40k subsample)**: MAE ≈ 0.045, R² ≈ 0.9997
- **Linear models**: R² ≈ 0.68 (dramatically outperformed by trees)

**Model deployment**:
- File: `models/orbitscreen_collision_model.joblib`
- Used by: Path evaluation orchestrator (`src/path/orbital_path_simulator.py`)

**Key insight**: `risk` is a strongly **nonlinear** function of covariance geometry features. The top 3 predictive features are:
1. `max_risk_scaling` (covariance scaling factor)
2. `max_risk_estimate` (alternate risk computation)
3. `mahalanobis_distance` (statistical distance between object states)

## Architecture Summary

Three independent but orchestrated subsystems:

```
CHARLIE
  ├─ Lifetime Subsystem (src/lifetime/)
  │    └─ Predicts total/remaining orbital lifetime
  │
  ├─ Collision Risk Subsystem (src/collision/)
  │    └─ Estimates collision probability from CDM features (Kelvins)
  │
  └─ Path Evaluation Subsystem (src/path/) — NEW
       ├─ Conjunction Analysis (SGP4 propagation, close approaches)
       ├─ Live Tracking (KeepTrack TLE fetch)
       └─ Integrated Risk Assessment (all three models combined)
```

Each model is **never relabeled** — lifetime is not collision probability, and vice versa. The orchestrator uses the outputs correctly.

## Key Design Decisions

(Do not relitigate without good reason)

- **Two separate models, not one.** Lifetime prediction and collision
  risk are architecturally distinct — a lifetime model was never meant
  to answer "will this collide," and vice versa.
- **Event-grouped splitting for collision data**, **time-based split for
  lifetime data** (with a group-based split also reported) — different
  leakage risks require different validation strategies.
- **Active/station-kept objects are excluded from lifetime prediction**
  (verified against CelesTrak's original status codes, which KeepTrack's
  SATCAT-style records are mapped onto: `+`, `P`, `B`, `S`, `X`)
  — a real bug (ISS mispredicted at 194 days vs. real 27+ years) led to
  this guard, not a hypothetical concern.
- **Path evaluation is orchestrated last** — lifetime + collision models
  must be verified independently before being composed into higher-level
  workflows.
- **UI is last**, after all models and workflows are validated — not built in parallel.

## Path Evaluation Workflows

The **Path Evaluation Subsystem** (`src/path/`) answers two operational questions:

### 1. Operational Analysis (Active Satellite)
```
Input: Satellite NORAD ID (e.g., ISS=25544)
  ↓
1. Fetch live TLE from KeepTrack
2. Look up SATCAT metadata (launch date, active status, decay date)
3. Predict remaining lifetime (if passive orbit)
4. Compute conjunctions with debris (if debris catalog available)
5. Classify risk and generate recommendations
  ↓
Output: Risk report with status (NOMINAL/CAUTION/RISK/CRITICAL)
```

**Example**: "My satellite is at risk of collision with Fengyun 1C debris in 3 days. Recommend evasive maneuver."

### 2. Hypothetical Path Planning
```
Input: Candidate orbital parameters (perigee, apogee, inclination)
  ↓
1. Synthesize TLE from parameters
2. Query debris catalog in similar altitude/inclination band
3. Compute conjunctions for all debris objects
4. Score orbit safety (SAFE/CAUTION/RISK)
5. Suggest safer orbital alternatives
  ↓
Output: Safety assessment + re-orbit recommendations
```

**Example**: "Proposed 400×450 km, 51.6° orbit is safe. An altitude shift to 430×480 km would reduce conjunction risk by 40%."

**Full documentation**: See [PATH_EVALUATION_GUIDE.md](docs/PATH_EVALUATION_GUIDE.md)

## Next: Building the Streamlit UI

Now that all three models are trained, verified, and integrated:
1. **Lifetime** model: ✅ Works, tested on ISS
2. **Collision Risk** model: ✅ Works, R² ≈ 0.9998 on Kelvins test set
3. **Path Evaluation** orchestrator: ✅ Works, integrates all three

The UI (`app.py`) can be built last, with confidence that the backend is solid.

## Collision association fix

The live conjunction screen no longer treats every NORAD record as a separate
physical spacecraft. Before collision-risk classification, operational targets
are compared with candidate catalog objects using a physics-based co-location
test. The test requires similar semi-major axis, eccentricity, and inclination,
plus small propagated relative distance and relative velocity over a 2-hour
window. Matching records are reported as `associated_objects` and excluded from
collision-risk counts. NORAD IDs and object names are not used as the deciding
physics test.
