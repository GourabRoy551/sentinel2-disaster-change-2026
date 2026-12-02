# Sentinel-2 Disaster Change 2026

This repository has the code and documentation for the Kaggle dataset **[Sentinel-2 Disaster Change 2026](https://www.kaggle.com/datasets/gourabroy553/sentinel2-disaster-change-2026)**. The dataset pairs Sentinel-2 images from before and after 2026 natural disasters with change masks: 3,850 pairs from 317 events, mostly wildfires and floods. It includes:
- the pipeline that built it
- the tests
- the notebooks used to explore and verify it
- the reports from its independent verification and publication

**The data itself (about 7.5 GB of GeoTIFFs, masks and tables) is not stored here.** Download it from Kaggle. A companion notebook is also on Kaggle: [Sentinel-2 Disaster Change 2026: first look](https://www.kaggle.com/code/gourabroy553/sentinel-2-disaster-change-2026-first-look).

![Before/after examples](assets/cover.png)

## What the dataset contains

- **Pairs:** 3,850 before/after pairs, each 256 × 256 pixels at 10 m (2.56 × 2.56 km).
- **Image channels:** 11 per image (ten spectral bands plus the SCL scene classification layer).
- **Events:** 317 with retained pairs, from a catalog of 400 events in 134 countries and territories, with start dates in January–November 2026.
- **Hazards:** 2,260 wildfire, 1,505 flood, 70 storm and 15 volcano pairs.
- **Labels:** 1,509 pairs use expert Copernicus EMS polygons. The other 2,341 use spectral weak labels (dNBR for wildfire, MNDWI change for flood).
- **Mask values:** 0 unchanged, 1 changed, 255 ignore.
- **Splits:** by event, with 2,695 train, 577 validation and 578 test pairs. South America is flagged as a geographic hold-out.

The [Kaggle page](https://www.kaggle.com/datasets/gourabroy553/sentinel2-disaster-change-2026) has the full dataset card. It covers band table, reflectance conversion, label methods and quality flags, verified benchmarks, and limitations. A copy is in [`docs/publication/kaggle_description.md`](docs/publication/kaggle_description.md).

## Repository layout

| Path | Contents |
|---|---|
| `build_dataset.py` | Entry point of the build pipeline (events → scenes → chips → labels → QA → splits → package) |
| `src/` | Pipeline modules: event catalogs (CEMS, GDACS, EONET), STAC scene search, chip extraction, labels, QA, splits, packaging, privacy checks |
| `tests/` | Pytest suite used to accept the build |
| `requirements.txt`, `requirements-lock.txt` | Dependencies (the lock file pins the exact versions used) |
| `HOW_TO_RUN.md` | How to run the build |
| `LICENSES.md` | Source terms and attribution |
| `notebooks/starter_notebook.ipynb` | Original starter notebook |
| `notebooks/first_look_kaggle.ipynb` | The companion notebook published on Kaggle |
| `notebooks/dataset_verification.ipynb`, `verify_utils.py` | Independent verification notebook, with an executed copy |
| `docs/verification/` | Verification report, checks (58 pass, 9 warnings, 0 failures), experiment results, benchmark table |
| `docs/publication/` | Kaggle page text, publication decisions, and remote integrity check (all 17,704 files hash-matched on Kaggle) |
| `docs/prompts/` | The task prompts used to build and verify the dataset |
| `docs/` (other) | Build summary, QA report, build decisions and the original build-time dataset card |
| `scripts/publication/` | Scripts that packed and verified the upload archive |

## Rebuilding

Running `build_dataset.py` queries the public CEMS, GDACS and NASA EONET catalogues and Sentinel-2 STAC catalogues (Earth Search, Planetary Computer). It writes `cache/`, `raw/`, `work/` and `upload/` folders, which are ignored by git. See `HOW_TO_RUN.md`.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements-lock.txt     # Windows; use .venv/bin/pip elsewhere
python build_dataset.py --quick                        # small test build
python build_dataset.py --stage all                    # full build (hours)
pytest
```

Source catalogues and imagery change over time, so a rebuild will not reproduce the published 2026 snapshot exactly. Use the Kaggle dataset for the released version.

## Licence and credits

The dataset compilation, derived labels, documentation and builder code are released under CC BY 4.0. Contains modified Copernicus Sentinel data 2025–2026. Expert labels come from the Copernicus Emergency Management Service (© 2026 European Union), with per-pair activation and product credits in the dataset. Full source terms are in [`LICENSES.md`](LICENSES.md).
