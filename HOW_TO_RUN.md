# Reproduce the snapshot

Use Python 3.11 or 3.12. All files and temporary directories belong under this project root.

```powershell
New-Item -ItemType Directory -Force work/tmp | Out-Null
$env:TEMP="$PWD\work\tmp"
$env:TMP=$env:TEMP
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --cache-dir cache/pip -r requirements-lock.txt
.venv\Scripts\python.exe build_dataset.py --quick
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe build_dataset.py --stage all
.venv\Scripts\python.exe -m pytest
```

The quick run uses work_quick and upload_quick. It selects a flood, wildfire and additional CEMS event, targeting at most 30 pairs. The full run uses work and upload, at most 400 catalog rows (including exclusions) and 9000 pairs, within the configured size ceiling. Tests inspect the quick build and, when available, the full build.

Each completed stage has a marker, and API responses and source windows are cached. Reruns safely skip completed work. Resume an interrupted chip stage with `python build_dataset.py --stage chips --resume`. Use the same environment and configuration to resume. To intentionally rebuild a completed stage after changing configuration, remove that stage's marker and its downstream markers from the intended work folder; preserve source caches. Configuration overrides include EVENT_START, EVENT_END, MAX_EVENTS, MAX_CHIPS_TOTAL, MAX_POS_PER_EVENT, MAX_TOTAL_GB, MAX_INVALID_FRAC and S2E_USER_AGENT.

The offline `reconcile` stage runs after labels and before QA, including when existing source/chip checkpoints are resumed. It preserves original source endpoints while recording cutoff censoring, creates independent date-mismatch/suspect flags, and normalizes auxiliary wildfire severity to binary change support. It never changes primary imagery or binary masks. Existing changed severity files are backed up under reports/remediation/before_rebuild/severity. Reconciliation is idempotent and records per-file pixel hashes and changes. Run `python build_dataset.py --stage reconcile` before directly repackaging a snapshot produced by an older policy. GeoJSON packaging preserves full double precision, validates the round-trip, and records verified Natural Earth topology repairs.

No credentials are required. Earth Search is primary; Planetary Computer is the public fallback. No full Sentinel-2 tile download is performed. Keep API and COG parallelism at four workers. No Kaggle publishing command exists in this project. The publisher uses upload, reports/cover.png and starter_notebook.ipynb separately.

The dataset account placeholder is read from the provided prompt, or S2E_KAGGLE_ID. Standalone source archives use a generic owner placeholder when neither is available. The personal account identifier is confined to the required metadata field.

The notebook auto-detects Kaggle input or local upload. It defaults to QUICK=True for a small CPU demonstration; GPU full mode is available by setting QUICK=False. This build measures the CPU runtime. GPU execution time is a target that has not been measured on Kaggle. Source archives deliberately omit caches, raw products, outputs, virtual environments and logs.
