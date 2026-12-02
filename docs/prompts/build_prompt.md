# CODEX PROMPT — Sentinel-2 Disaster Change 2026 (before/after image dataset for Kaggle)

You are Codex working on a Windows machine in the folder `D:\kaggle\Sentinel2_Events_2026` (the project root).
Build, end to end and fully automatically, a **Kaggle-ready image dataset of Sentinel-2 before/after chips for natural-disaster events that happened in 2026**, with change masks, metadata tables, a starter notebook and tests.

**You do NOT publish to Kaggle.** You stop when the `upload/` folder is complete and every acceptance check in §13 passes. Publishing is done separately afterwards.

Work autonomously. Do not ask questions; when something is ambiguous take the most reasonable choice, write it down in `reports/decisions.md`, and carry on. When an external API behaves differently from what this prompt describes, **inspect the real response, adapt, and record the change in `reports/decisions.md`** — never hard-fail on a schema surprise.

---

## 0. Ground rules (read first)

1. **No personal data anywhere.** No email address, name, username, token or local path (`C:\Users\...`) may appear in any file under `upload/`, in the notebook, in logs copied to `upload/`, or in `source.zip`. HTTP `User-Agent` is read from env var `S2E_USER_AGENT`, defaulting to `Sentinel2Events2026-builder/1.0 (+https://www.kaggle.com)`. Add a test that greps `upload/` for `@`-email patterns, `C:\\Users`, `token`, `apikey`, `password`.
2. **No credentials required by default.** Primary imagery source is public with no auth (Earth Search on AWS). If you ever use an optional source that needs a key (CDSE, NASA FIRMS), read it from env vars only (`CDSE_USER`, `CDSE_PASSWORD`, `FIRMS_MAP_KEY`), never write it to disk, and the pipeline must still complete without it.
3. **Be polite to APIs.** Retries with exponential backoff (tenacity), max 4 parallel HTTP workers, cache every API response to `cache/` (JSON) so reruns are free. Never download full Sentinel-2 tiles: read only the windows you need from Cloud-Optimized GeoTIFFs.
4. **Resumable.** Every stage writes its outputs and a `_DONE` marker; rerunning skips finished work. A crash mid-way must not corrupt finished chips (write to `*.tmp` then rename).
5. **Licensing first.** Only redistribute data whose terms allow it, and record attribution per row (see §9).
6. **Size budget:** final `upload/` ≤ **15 GB** (config `MAX_TOTAL_GB`). Target 6–12 GB.
7. Python **3.11 or 3.12**, virtual env `.venv` in the project root. Pin versions in `requirements-lock.txt`.

---

## 1. Goal and dataset definition

**Name:** Sentinel-2 Disaster Change 2026
**Kaggle slug (placeholder, used only in metadata):** `gourabroy553/sentinel2-disaster-change-2026`
**Time window:** events whose start date is between **2026-01-01 and 2026-11-30** (config `EVENT_START`, `EVENT_END`).
**Hazards (in priority order):**
- `flood` (incl. flash flood, storm surge flooding)
- `wildfire`
- `storm` (tropical cyclone, only when it produced mapped flooding or visible damage)
- `landslide`, `volcano` (include if mapped products exist; small counts are fine)
- Exclude earthquakes unless a CEMS product shows a visible surface change (building damage at 10 m is mostly not visible — record as excluded in `events` with `excluded_reason`).

**One sample = one chip pair:** a `pre` image and a `post` image of the same 256 × 256 px window (10 m → 2.56 km × 2.56 km), on the same grid, plus a `mask` of what changed.

**ML tasks the dataset must support (mention them in the README):**
1. Binary change segmentation (flooded / burnt vs not) — the main task.
2. Chip-level hazard classification (flood / wildfire / storm / landslide / volcano / no_change).
3. Pre/post change detection benchmarking with spectral-index baselines (dNBR, ΔMNDWI).

---

## 2. Project layout to create

```
Sentinel2_Events_2026/
  CODEX_PROMPT.md            (this file — do not edit)
  README.md                  (becomes the Kaggle description; see §11)
  HOW_TO_RUN.md
  requirements.txt / requirements-lock.txt
  pytest.ini  .gitignore
  build_dataset.py           (single entry point, see §12)
  src/
    config.py                (all settings; no secrets; env-var overrides)
    http.py                  (session, retries, cache, user agent)
    events_cems.py           (Copernicus EMS Rapid Mapping)
    events_gdacs.py          (GDACS)
    events_eonet.py          (NASA EONET, wildfire backup)
    events_merge.py          (dedupe + unify catalog)
    labels.py                (CEMS vector products -> masks; spectral weak labels)
    stac_search.py           (find pre/post scenes)
    chips.py                 (windowed reads, resampling, cloud scoring, writing)
    qa.py                    (quality checks + contact sheets)
    splits.py
    package.py               (build upload/, metadata json, source.zip)
  notebooks/starter_notebook.ipynb
  tests/
  cache/  raw/  work/  reports/  upload/
```

---

## 3. Environment setup (Windows)

- Create `.venv` and install: `pystac-client`, `planetary-computer`, `rasterio`, `rioxarray`, `xarray`, `odc-stac` (or `stackstac`), `geopandas`, `shapely>=2`, `pyproj`, `pyogrio`, `numpy`, `pandas`, `pyarrow`, `requests`, `tenacity`, `tqdm`, `pillow`, `matplotlib`, `scikit-image`, `pytest`, `nbformat`, `nbclient`, `kaggle` (only to validate metadata format — do not upload).
- Use pip wheels (rasterio/pyogrio ship GDAL on Windows). If a wheel fails, try the other Python minor version before anything else; record the outcome.
- Set these GDAL env vars inside `src/config.py` before any rasterio import:
  `AWS_NO_SIGN_REQUEST=YES`, `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`, `CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif,.TIF,.tiff`, `GDAL_HTTP_MAX_RETRY=5`, `GDAL_HTTP_RETRY_DELAY=2`, `VSI_CACHE=TRUE`, `GDAL_CACHEMAX=512`.

---

## 4. Stage 1 — Event catalog

Build `work/events.parquet` with one row per event. Use three sources, all public with no key:

### 4a. Copernicus EMS Rapid Mapping (PRIMARY — has expert-drawn labels)
- Activation list: `https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations-info/` (paginated with `limit`/`offset`, `next` links). A broader list also exists at `https://mapping.emergency.copernicus.eu/activations/api/activations/`. The Activation Viewer links an OpenAPI spec — fetch it and use it to find the per-activation detail endpoint (AOIs, products, download links).
- Keep activations with event date in the window and hazard in scope. Store: `emsr_code`, `name`, `event_type`, `event_time`, `activation_time`, `countries`, AOI geometries, list of products.
- For each AOI, find the **delineation** and **grading** products (and their "observed event" layers: flooded area, burnt area, landslide, lava, etc.). Download the vector packages (zip/GeoJSON/shapefile) into `raw/cems/<EMSR>/<AOI>/`. Record the product's **post-event image date and sensor** if given.
- Record the license/attribution text published by CEMS (expected: free and open, attribution "© European Union, Copernicus Emergency Management Service"). Verify on the CEMS site and copy the exact wording into `LICENSES.md`.

### 4b. GDACS (secondary catalog, broad coverage)
- `https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH?eventlist=FL;WF;TC;VO&fromdate=2026-01-01&todate=2026-11-30&alertlevel=green;orange;red` (paginate if needed; query month by month if results are capped). Details per event via `geteventdata?eventtype=..&eventid=..` (affected-area geometry).
- Keep orange/red alerts plus green floods/wildfires with a polygon. Store `gdacs_id`, type, alert level, dates, country, geometry, severity text.

### 4c. NASA EONET v3 (wildfire backup)
- `https://eonet.gsfc.nasa.gov/api/v3/events/geojson?category=wildfires&start=2026-01-01&end=2026-11-30&status=all`. Use only events with ≥ 1 geometry point; buffer points 5 km for AOI.

### 4d. Merge
- Deduplicate across sources: same hazard type, centroid within 50 km, dates within 10 days → one event; prefer CEMS fields. Keep `source_ids` (list) for traceability.
- Final columns: `event_id` (e.g. `EV2026_0001`), `hazard`, `subtype`, `event_start`, `event_end` (nullable), `country_iso3`, `country_name`, `centroid_lon/lat`, `aoi_geometry` (WKT + GeoParquet geometry), `label_source` (`cems` | `spectral_weak`), `sources`, `source_ids`, `alert_level`, `excluded_reason`.
- Cap: max **400 events**, choose by (1) has CEMS labels, (2) alert level, (3) hazard balance (aim ≥ 30 % wildfire, ≥ 40 % flood), (4) geographic spread (no single country > 15 %).

---

## 5. Stage 2 — Scene search (pre and post)

- STAC: Earth Search `https://earth-search.aws.element84.com/v1`, collection **`sentinel-2-c1-l2a`** (COGs in public bucket `e84-earth-search-sentinel-data`, no auth). Fallback: Microsoft Planetary Computer `https://planetarycomputer.microsoft.com/api/stac/v1`, collection `sentinel-2-l2a` (sign hrefs with `planetary_computer.sign`). Record which provider served each scene.
- **Do not hard-code asset names**: inspect one item and map asset keys (`blue/green/red/nir/rededge1/rededge2/rededge3/nir08/swir16/swir22/scl` or `B02…B12/SCL`) in `config.BAND_MAP`.
- Windows per hazard (configurable):
  - flood: pre `[start-60d, start-3d]`, post `[start, start+12d]` (or CEMS post-image date ±3 d when known — prefer that; the label was drawn from it)
  - wildfire: pre `[start-45d, start-1d]`, post `[start+3d, start+40d]` (after fire is out; use `event_end` if known)
  - storm/landslide/volcano: pre `[start-60d, start-1d]`, post `[start, start+30d]`
- Query with scene-level `eo:cloud_cover < 70`, then score candidates by **chip-level** clear fraction from SCL (step 6). Pick the pre scene with the most clear pixels (tie-break: closest date); same for post. Pre and post must share the **same MGRS tile and CRS** if possible; otherwise reproject post onto the pre grid.
- Save `work/scenes.parquet`: `scene_id`, `event_id`, `role` (pre/post), `datetime`, `platform` (S2A/S2B/S2C), `mgrs_tile`, `epsg`, `cloud_cover_scene`, `provider`, `stac_href`.

---

## 6. Stage 3 — Chips

**Chip grid:** for each event AOI, lay a 256 × 256 px grid at 10 m on the pre scene's CRS, aligned to the 10 m pixel grid. Candidate chips = grid cells intersecting the AOI.

**Sampling per event (configurable):**
- Positive chips: change fraction (from labels, §7) ≥ 1 %. Up to `MAX_POS_PER_EVENT = 40`.
- Negative chips: inside or ≤ 5 km from the AOI with change fraction = 0. Up to `0.5 × positives` (min 3).
- Overall cap `MAX_CHIPS_TOTAL = 9000` pairs; stop adding events when the size budget is near.

**Bands (12, all resampled to 10 m, order fixed and documented):**
`B02, B03, B04, B08` (10 m), `B05, B06, B07, B8A, B11, B12` (20 m → 10 m bilinear), `SCL` (nearest), plus a computed `valid` mask is NOT a band — it goes into the mask file. Store reflectance as **uint16** exactly as delivered (document the scale/offset from the item metadata — Collection 1 has an offset of -1000 for processing baseline ≥ 04.00; record `boa_offset` per scene and **do not** silently apply it; the notebook shows how).

**Cloud/quality per chip (from SCL):** invalid classes = 0 (nodata), 1 (saturated), 3 (cloud shadow), 8, 9 (cloud medium/high), 10 (cirrus). Drop the pair if pre or post invalid fraction > 20 % (config). Keep `pre_clear_frac`, `post_clear_frac`.

**Files per chip pair** (`chip_id` = `<event_id>_<row>_<col>`):
- `images/pre/<chip_id>.tif` — 11-band uint16 GeoTIFF (10 spectral + SCL), DEFLATE + predictor 2, tiled 256, with CRS/transform and band descriptions.
- `images/post/<chip_id>.tif` — same.
- `masks/<chip_id>.tif` — uint8: `0` no change, `1` change, `255` ignore (cloud/nodata in either date, or outside labelled area).
- `previews/<chip_id>.jpg` — one 768 × 256 strip: pre RGB | post RGB | mask overlay (2–98 % stretch per chip). This is what learners will look at first.

Write chips with a process pool (4 workers). Log failures to `reports/chip_failures.csv` and continue.

---

## 7. Stage 4 — Labels

1. **CEMS labels (`label_source = cems`, preferred).** Rasterize the observed-event polygons (flooded area, burnt area, landslide, lava flow…) onto each chip grid (`rasterio.features.rasterize`, `all_touched=False`). Outside the CEMS AOI extent → 255. Permanent water bodies in "hydrography" layers are NOT change. Record the CEMS product id and its source-image date; if that date differs from our post scene by > 5 days, set `label_date_gap_days` and flag `label_quality = "date_mismatch"`.
2. **Spectral weak labels (`label_source = spectral_weak`)** for events with no CEMS vectors:
   - wildfire: dNBR = NBR_pre − NBR_post, NBR = (B08 − B12)/(B08 + B12). change if dNBR ≥ 0.27 (moderate-low severity and above, USGS classes); also store a 4-class severity raster for wildfire chips in `masks_severity/` (0 unburnt, 1 low 0.1–0.27, 2 moderate 0.27–0.66, 3 high ≥ 0.66).
   - flood: MNDWI = (B03 − B11)/(B03 + B11). change if MNDWI_post > 0.0 and MNDWI_pre ≤ 0.0.
   - Clean with a 3×3 morphological opening, drop blobs < 20 px.
   - Always set `label_quality = "weak"`.
3. For **every** chip compute the spectral baseline mask too (stored only as metrics in `chips` table: `baseline_iou_vs_label`) so users can see how hard each chip is.

---

## 8. Stage 5 — QA, splits, tables

**QA (`src/qa.py`), write `reports/qa_report.md`:**
- pre/post/mask have identical shape, CRS, transform (assert).
- mask values ⊂ {0,1,255}; ignore fraction ≤ 40 %.
- no all-zero/all-nodata images; reflectance sanity (median of B04 over clear pixels between 100 and 6000).
- pre date < event_start ≤ post date (except floods where CEMS image date rules).
- duplicates: identical windows across overlapping events → keep one.
- contact sheets: `reports/contact_sheet_<hazard>.jpg`, 36 random previews per hazard. Look at them is not possible for you — instead also compute and report per-hazard mean change fraction and baseline IoU; flag events whose label/baseline IoU < 0.05 as `label_quality = "suspect"` (keep them, flagged).

**Splits (`src/splits.py`):** split **by event**, never by chip (no leakage). 70 / 15 / 15 train / val / test, stratified by hazard, deterministic seed 42. Additionally a `geo_holdout` column: all events in one held-out continent (pick the one with 8–15 % of chips) for a domain-shift test.

**Tables** (each as CSV + Parquet; GeoParquet + GeoJSON for geometries):
- `events` — §4d columns + `n_chips`, `n_pos_chips`, `split`.
- `scenes` — §5.
- `chips` — `chip_id`, `event_id`, `hazard`, `split`, `geo_holdout`, `pre_scene_id`, `post_scene_id`, `pre_date`, `post_date`, `days_pre_to_event`, `days_event_to_post`, `epsg`, `bounds_*` (native CRS) + `lon/lat` centroid, `change_frac`, `ignore_frac`, `pre_clear_frac`, `post_clear_frac`, `label_source`, `label_quality`, `label_date_gap_days`, `baseline_iou_vs_label`, `is_positive`, file paths (relative), `attribution`.
- `bands` — band index, name, wavelength, native resolution, scale/offset notes.
- `event_aois.geojson` — one feature per event.
- `daily_counts` — events and chips per month and hazard (for EDA).

---

## 9. Licensing and attribution

Write `upload/LICENSES.md` and per-row `attribution`:
- Sentinel-2: "Contains modified Copernicus Sentinel data 2026" (Copernicus free, full and open data policy). Verify wording on the official Copernicus/ESA legal notice page and cite it.
- CEMS products: exact attribution text from the CEMS site (verify; expected "© European Union, Copernicus Emergency Management Service").
- GDACS / EONET: we redistribute only derived event metadata (dates, type, AOI geometry, IDs, links). Read each site's terms; if redistribution of their geometry is not allowed, keep IDs + links only and say so. Record the decision.
- Dataset license on Kaggle: **CC BY 4.0** (attribution-preserving, compatible with the sources). If any source's terms conflict, choose "Other (specified in description)" and explain in README. Record in `reports/decisions.md`.

---

## 10. Packaging for Kaggle (`upload/`)

```
upload/
  README.md            (copy of the dataset description)
  LICENSES.md
  dataset-metadata.json
  events.csv  events.parquet
  scenes.csv  scenes.parquet
  chips.csv   chips.parquet
  bands.csv
  daily_counts.csv
  event_aois.geojson
  images/pre/*.tif
  images/post/*.tif
  masks/*.tif
  masks_severity/*.tif   (wildfire only)
  previews/*.jpg
  source.zip            (src/, build_dataset.py, requirements*.txt, tests/ — NO cache, raw, work, logs, .venv)
```
- Kaggle unzips nothing for us; keep plain folders. Keep total file count reasonable (expected ~30–40k files). If > 60k, shard images into subfolders by `event_id`.
- `dataset-metadata.json` (Kaggle format): `title` (≤ 50 chars, e.g. "Sentinel-2 Disaster Change 2026"), `subtitle` (20–80 chars), `id` placeholder above, `licenses: [{"name": "CC-BY-4.0"}]`, `keywords` (≥ 5: "earth and nature", "satellite imagery"/"image", "computer vision", "environment", "natural disasters" — use existing Kaggle tag names if possible), `description` = README, and a `resources` entry for **every** CSV/Parquet/GeoJSON file with a description and a schema listing **every column** with a description and type. Image folders get a resource description too.
- Cover image: `reports/cover.png`, 1200 × 600, a 2 × 3 grid of striking pre/post pairs (one flood, one wildfire per row). Not uploaded inside the data, kept for the publisher.
- Do NOT run `kaggle datasets create` or `version`.

---

## 11. README.md (Kaggle description) must contain

1. One-paragraph summary with headline numbers (events, chip pairs, hazards, countries, size, date range).
2. Why it's useful (fresh 2026 events, expert labels from CEMS, event-wise splits).
3. Folder and file guide; band table; mask value legend; how to read a chip in 5 lines of rasterio.
4. How labels were made (CEMS vs weak), `label_quality` meaning, known limitations (10 m resolution, clouds, label/image date gaps, weak-label noise, earthquakes excluded).
5. Splits and the geo hold-out.
6. Baseline results from the starter notebook (fill in real numbers after §12 step 8).
7. Sources with links, attribution block, license.
8. Collection methodology (summary of this pipeline) and update frequency "Never" (one-time 2026 snapshot).
- No personal info. No emojis needed.

---

## 12. `build_dataset.py` — stages and CLI

```
python build_dataset.py --stage all        # events → scenes → chips → labels → qa → splits → package → notebook
python build_dataset.py --quick            # 3 events (1 flood, 1 wildfire, 1 CEMS), ≤ 30 chips, writes to work_quick/ & upload_quick/
python build_dataset.py --stage chips --resume
```
Order of work for you (Codex):
1. Set up env, write `config.py`, `http.py`.
2. Implement and run Stage 1; print counts by source/hazard/month to `reports/events_summary.md`.
3. Implement Stage 2 on 3 events; verify one scene pair loads.
4. Implement Stages 3–4; run `--quick`; check shapes/alignment with tests.
5. Write tests (§13) and make them pass on the quick build.
6. Run the full build (`--stage all`). It may take hours; log to `logs/full_build.log`, resume on failure.
7. QA + splits + package.
8. Write and execute the starter notebook locally against `upload/` (CPU is fine, small subset) to fill baseline numbers into README.
9. Write `reports/build_summary.md` (final counts, size, time, failures, decisions) and `HOW_TO_RUN.md`.

### Starter notebook (`notebooks/starter_notebook.ipynb`, also copied as `upload/../starter_notebook.ipynb` for the publisher)
- Reads from `/kaggle/input/sentinel2-disaster-change-2026/` with a fallback to a local `upload/` path (auto-detect).
- Sections: intro → load tables → EDA (events map with lat/lon scatter on a world outline from naturalearth via geopandas if available, chips per hazard/month, cloud stats) → visualise 6 pre/post/mask triplets → spectral baselines (dNBR, ΔMNDWI) with IoU/F1 on test split → a **small Siamese U-Net** in PyTorch (6-channel or shared-encoder, input bands B02,B03,B04,B08,B11,B12, normalise with per-band stats computed on train), train ≤ 10 epochs, report test IoU/F1 per hazard vs the baseline → per-hazard failure examples → how to cite.
- Must run on a Kaggle GPU (T4/P100) in **< 25 min**, and on CPU with `QUICK=True` in < 10 min. No internet needed in the notebook.
- No personal data in outputs.

---

## 13. Tests and acceptance criteria

`pytest` must pass (tests use the quick build fixtures and, if present, sample 200 random chips of the full build):
- [ ] every `chip_id` in `chips` has pre, post, mask, preview files; and no orphan files exist.
- [ ] pre/post/mask same shape (256×256), CRS and transform; pre/post have 11 bands, uint16; mask uint8 ⊂ {0,1,255}.
- [ ] no event appears in more than one split; split ratios within ±5 % of target by chips.
- [ ] `pre_date < event_start` for non-flood; `post_date ≥ event_start` for all.
- [ ] all events in the window 2026-01-01..2026-11-30.
- [ ] every column of every table is described in `dataset-metadata.json`; JSON validates; title/subtitle lengths OK.
- [ ] privacy scan of `upload/` and `source.zip` finds no email, Windows user path, or secret-like string.
- [ ] `upload/` total size ≤ `MAX_TOTAL_GB`.
- [ ] README contains real numbers (no `TBD`, `XX`, `TODO`).
- [ ] notebook executes end-to-end with `QUICK=True` (nbclient).

**Done =** all tests pass, `reports/build_summary.md` exists, and the target numbers are met or the shortfall is explained:
≥ 150 events, ≥ 4,000 chip pairs, ≥ 40 % of chips with CEMS labels, ≥ 25 countries, both flood and wildfire ≥ 1,000 chips each.

---

## 14. Final message to print

When finished, print a short summary: counts (events / chips / by hazard / by label source / countries), `upload/` size and file count, test results, notable decisions, and the exact folder path that is ready for upload. Nothing else.
