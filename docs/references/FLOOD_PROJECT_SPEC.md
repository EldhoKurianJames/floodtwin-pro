# flood-project — Full Technical Analysis & Rebuild Specification

**Source repo:** https://github.com/EldhoKurianJames/flood-project (22 commits, ~9.5k lines: Python backend + a single-file HTML dashboard)
**Title:** AI-Driven Urban Flood and Traffic Risk Simulation System ("FloodAI Twin"), a B.Tech CSE final-year project (team of 4, Phase II)

This document has 3 parts:
1. **What the current repo does**: architecture, methods, tools, parameters and results.
2. **Weaknesses / gaps found in the code**: what to fix in the new version.
3. **A ready-to-paste master prompt** for Windsurf / Devin to build the improved version.

---

## PART 1 — WHAT THE CURRENT PROJECT DOES

### 1.1 One-paragraph summary
The system is an **urban flood digital twin**. A physics-based 2D hydrodynamic solver (**LISFLOOD-FP 8.x**) is run on many synthetic rainstorms sampled by Latin Hypercube Sampling. Its outputs train a **neural surrogate** (U-Net and Fourier Neural Operator) with a **physics-informed mass-balance loss**, so a flood can be predicted in milliseconds instead of minutes. A **deep ensemble (K=5) plus split-conformal calibration** gives calibrated uncertainty bounds. The predicted depth grids are sampled onto the **OpenStreetMap road network** to compute **road danger scores** and **vehicle-specific passability** (sedan, SUV, truck, emergency, auto-rickshaw). These feed **flood-aware emergency routing** (Dijkstra), **facility isolation detection** and **isochrones** for hospitals, fire stations and police. A **planning sandbox** lets users edit terrain (retention ponds, embankments, flood walls) and re-run the surrogate. Everything is served through a **FastAPI** backend and a **2D / 3D web dashboard**. Rainfall comes from live **Open-Meteo** forecasts, and the model was hindcast-validated on the **August 2018 Kerala flood** using **NASA GPM IMERG** and **ERA5**.

### 1.2 Study areas
| City | CRS | Grid | DEM | Notes |
|---|---|---|---|---|
| Thiruvananthapuram Central Catchment, Kerala (default) | EPSG:32643 (UTM 43N) | 150×150 cells @ 30 m = 4.5×4.5 km (20.25 km²) | FABDEM / Copernicus GLO-30 | Thampanoor, East Fort, Palayam, Pattom; terrain 5–80 m ASL; chosen over Kochi (ADR-001) because Kochi is too flat and tidal for a 30 m DEM |
| NYC Lower Manhattan (added later) | EPSG:32618 (UTM 18N) | 512×512 @ 2 m | USGS 3DEP LiDAR | Roads from Census TIGERweb, facilities from NYC OpenData; only 6 scenarios |

The study area is config-driven (`config/study_area.yaml`, Pydantic `StudyAreaConfig`), and the API has a `CITY_REGISTRY` with `/api/cities` and `/api/city/select` for switching cities.

### 1.3 Architecture: 8 modules
```
Data ingestion → LISFLOOD-FP simulation → Neural surrogate → Uncertainty (ensemble + conformal)
      → Road risk → Emergency access (routing / isolation / isochrones) → Planning sandbox
      → Service (FastAPI + scheduler) → Dashboard (2D Leaflet/MapLibre, 3D MapLibre terrain, Cesium 3D buildings)
```
Code layout: `src/{data,simulation,surrogate,uncertainty,road_risk,emergency,planning,service}`, CLI pipelines in `scripts/`, YAML configs in `config/`, data tracked with DVC, docs and ADRs in `docs/`, pytest tests in `tests/` (about 50 tests).

### 1.4 Module 1 — Data ingestion & grid alignment (`src/data/`)
| Layer | Source | Method |
|---|---|---|
| DEM | Copernicus DEM 30 m COG on AWS (FABDEM preferred if available locally) | Window streaming with `rasterio` (`from_bounds`), 0.02° buffer |
| Land cover | ESA WorldCover v200 (2021, 10 m) COG on AWS | Window streaming |
| Manning's n | Derived from WorldCover through a lookup table (`config/landcover_manning.yaml`, Chow 1959) | e.g. built-up 0.015, trees 0.10, grass 0.035, default 0.03 |
| Infiltration | Derived from WorldCover through a lookup table (`config/landcover_infiltration.yaml`, Rawls 1982 / SCS-CN / Green-Ampt asymptotic rates) | e.g. built-up 1 mm/h, trees 20 mm/h, water 0 |
| Roads | OpenStreetMap through **OSMnx** (`network_type="drive"`, simplified) with fallback across 3 Overpass endpoints | 10,475 segments → GeoPackage in UTM |
| Facilities | OSM `amenity` = hospital / clinic / fire_station / police (polygons converted to centroids) | 85 facilities → GeoPackage |
| Historical rain | **NASA GPM IMERG Final V07B** (half-hourly HDF5, 192 granules, Aug 15–18 2018) and **ERA5** `total_precipitation` (Copernicus CDS `cdsapi`, 744 h) | Nearest grid cell to the catchment centroid → mm/h time series |
| Forecast rain | **Open-Meteo** API (free, no key): 15-minute and hourly precipitation | `httpx` async |
| Design storms | **Chicago design hyetograph** (`r_factor` = peak position) and a uniform storm | Scaled to the target total depth |

Alignment: every raster is reprojected, clipped and resampled to one common grid (bilinear for continuous data, nearest for categorical). Each raster is exported as GeoTIFF and **ESRI ASCII (.asc)** for LISFLOOD-FP. `scripts/verify_alignment.py` checks bounds, resolution and CRS.

### 1.5 Module 2 — Physics simulation: LISFLOOD-FP (`src/simulation/`)
- Solver: **LISFLOOD-FP 8.1/8.2**, CPU build, double precision, NetCDF enabled. It uses the **`acceleration` local-inertial scheme** (de Almeida & Bates 2012) with adaptive time stepping; `fv1` is optional.
- `.par` templater: DEMfile, `manningfile`, `infilfile`, `rainfall` (uniform `.rain`) or `dynamicrainfile` (NetCDF with time in hours, x ascending, y **descending**, `rainfall_depth` in mm), `sim_time`, `saveint` / `massint` = 300 s, `depththresh` = 0.01.
- **Scenario design: Latin Hypercube Sampling** (`scipy.stats.qmc.LatinHypercube`). Parameters: duration 1–4 h, peak intensity 25–120 mm/h, total depth 30–140 mm, Chicago `r_factor` 0.2–0.65, Manning scale 0.85–1.15, infiltration scale 0.8–1.2.
- Parallel runner: `ProcessPoolExecutor`, resume / skip of completed runs, timeouts, CSV run log.
- Parser: reads `.wd` water-depth ASCII frames into (T, H, W) arrays and assembles `inputs_<id>.npz` (dem, manning, infiltration, rainfall[T,H,W]) and `targets_<id>.npz` (water_depth[T,H,W]).
- Benchmarks (ADR-002): 22,500 cells, about 16 MB RAM per run, 8.5 s for a 30-minute storm, about 12 min for a 3.5 h storm, zero mass-balance error.
- Actually produced: **about 30 scenarios (5 Tier-0 + 25 Tier-1), 60 .npz files, 874 time steps**. The plan targeted about 200+.

### 1.6 Module 3 — Neural surrogate (`src/surrogate/`)
- **Formulation:** autoregressive one-step emulator. Input has **5 channels** `[DEM_norm, manning, infiltration, rain_t, depth_{t-1}]`, output is **depth_t**, with dt = 300 s. At inference it is rolled out autoregressively from a dry start.
- **FloodUNet:** 3-level U-Net, base 32 features, DoubleConv (Conv3×3 → GroupNorm → GELU) ×2, MaxPool down, bilinear up, ReLU output (depth ≥ 0). About 1.95 M params.
- **FloodFNO2d:** lifting 1×1 conv → 4 Fourier layers (SpectralConv2d, modes 16×16, width 32, plus 1×1 bypass) → projection 128 → ReLU. About 2.11 M params.
- **Physics-informed loss:** `L = α_data·MSE (or Huber) + α_mass·|ΔV_pred − ΔV_expected| / (|ΔV_expected|+ε)` with ΔV_expected = Σ max(0, R − I)·cell_area·dt, α_data = 1.0 and α_mass = 0.05.
- **Training:** AdamW (lr 1e-3, wd 1e-4), cosine LR, batch 8, 20–30 epochs, CUDA AMP (disabled for FNO because of complex weights). Train/val is split **by scenario** (80/20, seed 42). Normalization stats come from the train set.
- **Experiment tracking:** **MLflow** (SQLite backend `outputs/tracking/mlflow.db`).
- **Metrics:** RMSE, MAE, max error, NSE, **CSI (Critical Success Index)** at 5/15/30 cm, mass error, latency.
- **Hardware:** RTX 4060 laptop (8 GB), WSL2 Ubuntu 24.04, PyTorch cu126.

### 1.7 Module 4 — Uncertainty quantification (`src/uncertainty/`)
- **Deep ensemble:** K = 5 U-Nets (seeds 42–46); pixel-wise mean and std.
- **Split-conformal calibration:** nonconformity score `|y − μ| / max(σ, 0.05)`, finite-sample quantile `ceil((n+1)(1−α))/n`, α = 0.10, q clipped to [1, 5]. Interval = `[max(0, μ − qσ), μ + qσ]`.
- **MC-Dropout** baseline (20 passes) as an ablation.
- **Metrics:** empirical coverage, mean interval width, **Gaussian CRPS**, reliability plot.
- **Confidence mask:** low confidence where σ ≥ 0.05 m.

### 1.8 Module 5 — Road risk (`src/road_risk/`)
- **Sampler:** interpolates points every 15 m along each road LineString and reads the nearest raster cell, giving mean, max and p95 depth per segment.
- **Danger score ∈ [0,1]:** piecewise depth→risk curve (≤5 cm → 0; 5–15 cm → 0–0.30; 15–30 cm → 0.30–0.70; 30–50 cm → 0.70–0.95; >50 cm → 1.0). Score = `0.7·risk(max) + 0.3·risk(mean)`, plus a **+0.10 epistemic penalty** on segments where the model is not confident (mean confidence < 0.8).
- **Vehicle passability** (`config/vehicle_thresholds.yaml`):
  | Vehicle | Warning depth | Max passable | Min speed factor |
  |---|---|---|---|
  | Sedan | 0.12 m | 0.20 m | 0.50 |
  | SUV | 0.22 m | 0.35 m | 0.65 |
  | Truck | 0.35 m | 0.50 m | 0.75 |
  | Emergency | 0.30 m | 0.45 m | 0.70 |
  | Auto-rickshaw | 0.10 m | 0.18 m | 0.40 |
  Speed falls linearly between the warning and max depths and is 0 beyond max. There is an optional "cautious rule" that uses the conformal upper bound instead of the mean.

### 1.9 Module 6 — Emergency access (`src/emergency/`)
- **Graph:** NetworkX `DiGraph` built from the roads GeoDataFrame. Edge weight is travel time; default speeds per OSM highway class (motorway 80 … residential 25, service 15 km/h); respects `oneway`.
- **Flood application per vehicle class:** impassable edges are removed and the rest are re-weighted as `t_flood = t / speed_factor + danger·100 s`.
- **Routing:** Dijkstra (`nx.shortest_path`), returning the path, travel time, length and merged LineString.
- **Isolation:** multi-source Dijkstra from boundary "entry nodes". A facility is isolated if no entry node can reach it. Reports access time.
- **Isochrones:** single-source Dijkstra with cutoffs of 5, 10 and 15 min. Reachable nodes are buffered by 50 m and unioned into polygons.

### 1.10 Module 7 — Planning sandbox (`src/planning/`)
- Edit operators on the DEM (rasterized with `rasterio.features.rasterize`):
  - `add_drain_basin`: lowers the DEM 2 m in a box.
  - `raise_road_embankment`: raises a buffered road 0.5 m.
  - `add_flood_barrier`: raises a line by 1.5 m, 6 m thick.
- Re-runs the ensemble surrogate rollout on the edited DEM.
- Diff: Δdepth, maximum and mean reduction, baseline vs edited inundated hectares, spared area and % reduction.

### 1.11 Module 8 — Service & dashboard (`src/service/`)
**FastAPI** endpoints:
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | health check |
| GET | `/api/cities`, POST `/api/city/select` | multi-city switch |
| GET | `/api/scenarios` | preset storms (e.g. 50-year cloudburst) |
| POST | `/api/forecast` | ensemble rollout for live Open-Meteo / preset / custom hyetograph |
| GET | `/api/risk/{t}` | road GeoJSON with danger and passability |
| POST | `/api/route` | flood-aware route GeoJSON |
| GET | `/api/isolation/{t}` | facility isolation GeoJSON |
| GET | `/api/isochrone` | reachability polygons |
| POST | `/api/planning/edit` | what-if intervention and diff |
| GET | `/api/terrain/3d` | 3D terrain and water mesh data |
| GET | `/api/config`, `/` | client config, serves the dashboard |

Other service pieces:
- **Scheduler:** async Open-Meteo fetcher (15-minute, falling back to hourly).
- **Dashboard:** a single 2,008-line `index.html` (vanilla JS, Inter font, dark UI) with 3 tabs:
  - **2D GIS map:** Leaflet with Esri / OSM / Satellite basemaps.
  - **3D terrain:** MapLibre GL v4 with terrain tiles, fill-extrusion flood water and a road risk layer.
  - **3D buildings:** CesiumJS 1.122 with World Terrain, OSM Buildings, a water mesh and a day/night toggle; needs `CESIUM_ION_TOKEN`.
- **Dashboard features:** "Fetch live weather" and "Run flood simulation" buttons, time slider with play, vehicle selector, click-to-route, hospital pins, and sandbox buttons (pond −2 m, wall +1.5 m).

### 1.12 Reported results (from `docs/report/08` and `outputs/`)
| Model | RMSE | MAE | NSE | CSI@30cm | Mass err | Latency/step |
|---|---|---|---|---|---|---|
| Physics U-Net | 0.126 m | 0.050 m | 0.486 | 0.344 | 4.2 % | 1.45 ms |
| FNO-2D | 0.182 m | 0.044 m | −0.064 | **0.000** | 100 % | 2.10 ms |
| Deep ensemble (K=5) | 0.159 m | 0.045 m | 0.188 | 0.074 | 58.7 % | 7.2 ms |

Other reported results:
- Conformal coverage was 95.5 % against a 90 % target; CRPS 0.0346 m.
- 2018 hindcast: peak IMERG rain 38.4 mm/h, peak depth 0.21 m, 690.66 ha inundated. Hotspots were matched to Thampanoor, Pazhavangadi and Karamana **qualitatively only**.
- Claimed speed-up is about 2000× (1.45 ms per step vs about 3.5 s solver).

### 1.13 Complete tools & technology list
- **Languages:** Python 3.10–3.12, JavaScript (vanilla), Bash, YAML
- **Physics solver:** LISFLOOD-FP 8.x (C++, OpenMP, NetCDF/HDF5), built with GCC / CMake
- **ML:** PyTorch (CUDA 12.6, AMP), NumPy, SciPy (`qmc` LHS, `stats`), pandas
- **Experiment tracking / data versioning:** MLflow (SQLite), DVC
- **Geospatial:** rasterio, GDAL / PROJ, geopandas, shapely, pyproj, OSMnx, NetworkX, xarray, netCDF4, h5py
- **Data sources:** Copernicus DEM / FABDEM, ESA WorldCover, OpenStreetMap (Overpass), NASA GPM IMERG (Earthdata), ERA5 (Copernicus CDS), Open-Meteo, USGS 3DEP LiDAR, Census TIGERweb, NYC OpenData
- **Backend:** FastAPI, Uvicorn, Pydantic, httpx, python-dotenv, PyYAML
- **Frontend:** Leaflet 1.9.4, MapLibre GL 4.5.2, CesiumJS 1.122 (Cesium ion), Esri / OSM tiles; Three.js was tried in an earlier commit
- **Plots:** matplotlib
- **Quality:** pytest, pytest-cov, ruff, mypy, pre-commit
- **Environment:** WSL2 Ubuntu 24.04, RTX 4060 8 GB

---

## PART 2 — WEAKNESSES & GAPS (what the new version must fix)

**Science / ML**
1. **Very small training set.** About 30 scenarios and 874 frames, against a plan of 200+. LHS covers only 1–4 h storms, a single Chicago hyetograph shape, and spatially uniform rain (dynamic NetCDF rain is off by default).
2. **Weak accuracy.** U-Net NSE is 0.49 and CSI@30cm is 0.34. FNO collapsed (CSI 0, mass error 100 %). The ensemble is *worse* than a single model.
3. **Train/inference mismatch.** Training is one-step teacher forcing, but inference is a long autoregressive rollout, so errors compound. There is no multi-step / pushforward / curriculum rollout training.
4. **Physics-loss unit bug.** `train.py` rebuilds rain and infiltration as `channel × 100`, but `FloodDataset` normalizes rain by the dataset max and infiltration by z-score. The mass-balance term therefore uses wrong units. It also ignores boundary outflow and has no momentum / continuity residual.
5. **Inputs lack hydrologically important features:** slope, flow accumulation, HAND, curvature, building footprints, drainage network and coordinates. No velocity is predicted, even though LISFLOOD can output discharge `qoutput`.
6. **Coarse resolution.** A 30 m DEM is coarser than road widths, and road depth uses a nearest-cell lookup.
7. **Ensemble is hard-coded to U-Net.** There are no simple baselines (`baselines.py` is planned but missing). The hyperparameter sweep and ablations are not done.
8. **Conformal calibration is basic.** It uses one global q pooled over all pixels and time steps, so it is not spatially or temporally adaptive, and coverage is 95.5 % against a 90 % target (over-wide intervals).
9. **Hindcast is qualitative only.** There is no comparison against observed flood extents (Sentinel-1 SAR, news / crowd reports or municipal records).

**Risk / routing**
10. The danger score ignores **flow velocity**; standard hazard ratings use depth × velocity (e.g. DEFRA FD2320 / Australian ARR hazard curves). Thresholds are not tied to vehicle physics such as buoyancy or stability.
11. Nearest-node lookup is an O(N) linear scan. `DiGraph` collapses parallel edges. Every query copies the whole graph. There is no time-dependent routing (a route doesn't account for the flood growing while you drive).
12. Isochrones use a buffered node union, not proper concave hulls or edge-based polygons.

**Engineering**
13. The frontend is one 2,008-line HTML file mixing Leaflet, MapLibre and Cesium from CDNs. The plan called for React + MapLibre + deck.gl.
14. There is no database (PostGIS), cache (Redis), job queue, auth, Docker or CI (no `.github/workflows`). API state is a global in-memory singleton.
15. The live forecast uses only the first hour (12 × 5 min) of the Open-Meteo forecast. `scheduler.py` has unreachable dead code and duplicate dict keys.
16. Planning edits have no solver re-verification, even though the plan required it. There is no polygon drawing, only preset buttons.
17. There are no alerts / notifications endpoint (`/api/alerts` was planned), no multi-user scenario saving and no report export.

---

## PART 3 — MASTER PROMPT FOR WINDSURF / DEVIN (copy everything below)

```
You are building "FloodTwin Pro" — a production-quality, research-grade AI-driven Urban Flood
& Traffic Risk Digital Twin. It is the improved successor of my college project
https://github.com/EldhoKurianJames/flood-project (use it as the reference/base; reuse its
methodology and configs, but re-architect and upgrade everything listed below).

## 0. Goal
Given rainfall (live forecast, historical event, or user-designed storm) for a city, predict
spatio-temporal flood depth AND velocity with calibrated uncertainty in seconds, convert it to
road hazard and vehicle passability, compute flood-aware emergency routing, facility isolation
and isochrones, let planners test interventions (ponds, walls, embankments, drains) in a sandbox,
and present everything in a modern 2D/3D web dashboard with alerts and reports.
Default study area: Thiruvananthapuram Central, Kerala (EPSG:32643, 4.5x4.5 km). Must be
city-agnostic via YAML config (also support NYC Lower Manhattan, EPSG:32618, 2 m LiDAR).

## 1. Tech stack (use these)
- Backend: Python 3.12, FastAPI (async), Pydantic v2, SQLAlchemy/GeoAlchemy2, PostgreSQL 16 +
  PostGIS 3 (+ pgRouting optional), Redis (cache + Celery/RQ job queue), MinIO/S3 for rasters,
  Cloud-Optimized GeoTIFF outputs, TiTiler (or rio-tiler) for dynamic raster tiles.
- ML: PyTorch 2.x + Lightning, Hydra configs, MLflow tracking + model registry, DVC for data,
  Optuna for hyperparameter sweeps, ONNX/TorchScript export for fast CPU inference.
- Geospatial: rasterio, GDAL, geopandas, shapely 2, pyproj, OSMnx, NetworkX (or igraph for speed),
  xarray, netCDF4, h5py, whitebox/pysheds (terrain derivatives), scipy.
- Physics: LISFLOOD-FP 8.2 (CPU + optional CUDA build) for ground-truth generation.
- Frontend: React 18 + TypeScript + Vite, MapLibre GL JS, deck.gl (raster/heatmap/path/polygon
  layers), CesiumJS (3D buildings, optional), Zustand/React Query, Tailwind + shadcn/ui,
  Recharts for hyetographs/uncertainty charts, Mapbox-GL-Draw / terra-draw for sandbox drawing.
- DevOps: Docker + docker-compose (api, worker, db, redis, minio, frontend, mlflow),
  GitHub Actions CI (ruff, mypy, pytest, frontend lint/test/build), pre-commit, .env config.

## 2. Data pipeline (Module 1) — keep + extend
- DEM: FABDEM/Copernicus GLO-30 (and USGS 3DEP / any LiDAR when available); stream COG windows.
- Land cover: ESA WorldCover v200 -> Manning n and infiltration via YAML lookup tables
  (keep values from original configs; add Green-Ampt/SCS-CN option).
- NEW static features: slope, aspect, curvature, flow accumulation (D8/D-inf), HAND
  (height above nearest drainage), TWI, distance-to-drain, building footprints (OSM/Microsoft/
  Google Open Buildings) rasterized as obstacles/roughness, impervious fraction, storm-drain
  network (OSM waterway=drain/canal) as sink capacity.
- Roads (OSMnx drive network, MultiDiGraph preserved), facilities (hospital, clinic,
  fire_station, police, shelter, school), stored in PostGIS.
- Rainfall: Open-Meteo forecast (use full 48-72 h, 15-min), GPM IMERG, ERA5, IMD gridded data,
  synthetic design storms (Chicago, SCS Type II, alternating block, Huff quartiles), IDF-based
  return periods (2/5/10/25/50/100 yr), spatially varying rain fields (moving storm cells).
- All rasters aligned to a common grid; validation script checks CRS/bounds/res/nodata.

## 3. Simulation & training data (Module 2)
- Jinja2 .par templater for LISFLOOD-FP (acceleration solver default, fv1 option), dynamic
  rainfall NetCDF (y descending), save depth AND velocity/discharge (qoutput) every 300 s.
- Scenario design: Latin Hypercube / Sobol over duration (0.5-24 h), peak intensity (10-200
  mm/h, log-uniform), total depth (20-500 mm), temporal pattern (categorical), spatial pattern
  (uniform / gradients / moving cell), antecedent wetness, Manning and infiltration multipliers,
  drain blockage %. Tiers: debug (5), train (>=300), val (40), calibration (40), test (40),
  extreme/OOD (30), terrain-edit scenarios (50) for the sandbox.
- Parallel runner (Celery/ProcessPool), resume, timeouts, mass-balance QA, run registry in DB.
- Store per-scenario tensors as Zarr/NetCDF with metadata; DVC-tracked.

## 4. Neural surrogate (Module 3) — major upgrade
- Inputs: static (DEM, slope, HAND, flow-acc, Manning, infiltration, buildings, drains,
  normalized coords) + dynamic (rain_t, cumulative rain, depth_{t-1..t-k}, velocity_{t-1}).
  Outputs: depth_t and velocity (u, v) or |v|_t.
- Architectures to implement and compare: (a) U-Net w/ attention + residual Δh prediction,
  (b) FNO / U-FNO (fixed: proper padding, normalization, real-valued AMP-safe weights),
  (c) ConvLSTM or temporal transformer (e.g. SwinUNet/ViT-based), (d) Graph Neural Network
  on mesh (optional), (e) simple baselines (persistence, linear, bathtub/HAND fill).
- Training: multi-step rollout loss / pushforward trick / curriculum on rollout length,
  noise injection on depth_{t-1}; split strictly by scenario; patch-based training for large
  grids with overlap-stitching inference.
- Physics-informed loss with CORRECT units: data loss (MSE/Huber, wet-cell weighting) +
  global mass balance incl. boundary outflow and infiltration + local continuity residual
  (∂h/∂t + ∇·(hv) = R − I) + non-negativity + smoothness; loss weights tuned with Optuna.
- Metrics: RMSE, MAE, NSE, KGE, peak-depth error, time-to-peak error, CSI/POD/FAR at
  5/15/30/50 cm, mass error %, rollout error growth curve, latency, speed-up vs solver.
- Track all runs in MLflow; register best model; export ONNX.

## 5. Uncertainty (Module 4)
- Deep ensemble (K=5, any architecture) + MC-dropout ablation + rainfall-forecast ensemble
  propagation (Open-Meteo ensemble API members).
- Conformal: locally-adaptive / Mondrian conformal per depth-bin and lead time, conformalized
  quantile regression option; target 90% coverage with tight intervals.
- Metrics: coverage, interval width, CRPS, reliability diagram, Brier score for exceedance
  probabilities; output P(depth > threshold) maps.

## 6. Road hazard & passability (Module 5)
- Sample depth & velocity along roads at <=5 m spacing with bilinear interpolation; per
  segment mean/max/p95 + upper conformal bound.
- Hazard = depth×velocity rating (DEFRA FD2320 / ARR 2019 hazard curves H1-H6) combined with
  depth curve; epistemic penalty when low confidence.
- Vehicle classes from YAML (sedan, SUV, truck, emergency, auto-rickshaw, two-wheeler, bus)
  with warning/max depth, stability criteria (depth-velocity), speed reduction curves; keep
  original thresholds as defaults. Cautious mode uses upper bound.

## 7. Emergency access (Module 6)
- OSMnx MultiDiGraph with travel-time weights (OSM maxspeed or class defaults), KD-tree nearest
  node, per-vehicle flood-weighted views (no full graph copies).
- Time-dependent flood-aware routing (A*/Dijkstra over time-expanded edges using depth at
  expected arrival time), k-alternative safe routes, route risk exposure score.
- Facility isolation (multi-source from boundary entry nodes), access-time degradation,
  population-served-at-risk (WorldPop), isochrones via concave hull of reachable edges
  (5/10/15 min), optimal ambulance/rescue staging suggestions.

## 8. Planning sandbox (Module 7)
- Draw polygons/lines on map: retention pond, drain/culvert (lower + sink), embankment,
  flood wall, permeable pavement (change infiltration/Manning), green roof, blockage removal.
- Instant surrogate re-run + diff (Δdepth map, spared hectares, roads reopened, facilities
  de-isolated, cost estimate per intervention); "Verify with solver" button that queues a real
  LISFLOOD-FP run and shows agreement; compare multiple saved plans side by side.

## 9. Service & dashboard (Module 8)
- REST + WebSocket API: /health, /cities, /scenarios, /forecast (async job + progress via
  WebSocket), /depth tiles (COG/XYZ), /risk/{t}, /route, /isolation/{t}, /isochrone,
  /planning/edit, /planning/verify, /alerts, /reports/{run_id} (PDF), /auth (JWT, roles:
  admin/planner/responder/viewer). OpenAPI docs.
- Scheduler: hourly Open-Meteo ingestion -> automatic ensemble forecast -> alerts when roads
  or facilities exceed thresholds (email/Telegram/SMS webhook).
- React dashboard: city switcher, rainfall source panel (live / historical / design storm
  builder with hyetograph editor), time slider + play, depth & probability heatmaps,
  uncertainty toggle, road hazard layer, vehicle selector, click-to-route with alternatives,
  facility status panel, isochrones, sandbox drawing tools + diff view, 3D view (MapLibre
  terrain + extruded buildings + water surface, optional Cesium), alerts banner, analytics
  charts, PDF/GeoTIFF/GeoJSON export, dark/light theme, responsive/mobile.

## 10. Validation
- Surrogate vs solver on held-out and OOD test sets (tables + plots).
- Historical hindcast: August 2018 Kerala flood (GPM IMERG + ERA5) and at least one other
  event; compare extents to Sentinel-1 SAR flood maps (Google Earth Engine / Copernicus EMS)
  and reported hotspots (Thampanoor, Pazhavangadi, East Fort, Karamana) using CSI/F1.
- Speed benchmark: surrogate vs LISFLOOD-FP per scenario.

## 11. Engineering requirements
- Monorepo: /backend (src/{data,simulation,surrogate,uncertainty,road_risk,emergency,
  planning,service}), /frontend, /configs (Hydra/YAML), /scripts (CLI with Typer),
  /docs (architecture, ADRs, report chapters), /tests, /infra (docker, compose).
- >=80% test coverage on backend; unit tests with synthetic grids/graphs; integration test
  running the full pipeline on a tiny 32x32 domain; Playwright e2e tests for the dashboard.
- Typed code (mypy strict on src), ruff, pre-commit, CI on every PR, reproducible seeds,
  structured logging, config-driven everything, README with one-command `docker compose up`.

## 12. Delivery order
1) repo scaffold + docker + CI, 2) data pipeline + PostGIS, 3) scenario generation + solver
runner, 4) surrogate v1 (U-Net multi-step) + MLflow, 5) UQ, 6) road hazard + routing,
7) API + React dashboard MVP, 8) sandbox + solver verification, 9) advanced models (FNO/
transformer) + Optuna, 10) validation & report, 11) alerts, auth, reports, polish.
After each phase: run tests, update docs, and show a demo.
```
