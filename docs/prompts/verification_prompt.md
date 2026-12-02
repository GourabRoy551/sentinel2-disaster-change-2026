# CODEX PROMPT: Verification notebook for "Sentinel-2 Disaster Change 2026"

You are Codex, working on Windows in `D:\kaggle\Sentinel2_Events_2026` (the project root).
The dataset is already built in `upload\` (about 7.5 GB, 17,676 files, 3,850 chip pairs, 317 events).
Your job is to build and run **one verification notebook**. It checks every file and every table in `upload\`, runs real experiments, and decides with evidence whether the dataset is **correct, publishable and usable**.

Work fully on your own and do not ask questions. Record your decisions in `reports/verification/decisions.md`.

---

## 0. Hard rules

1. **Read-only on the dataset.** Never modify, move, re-encode or delete anything in `upload\`, `work\`, `src\` or `notebooks\starter_notebook.ipynb`. The notebook must prove this:
   - At the start, record a manifest of `upload\`: path, size, mtime, and SHA-256 for all tables, JSON and Markdown files plus a deterministic 500-file sample of images.
   - At the end, recompute the manifest and assert it is identical.
   - When you find a problem, **report it and do not fix it**. Write each proposed fix into `reports/verification/fix_list.md`.
2. **Environment:** use the project's existing virtual environment `.venv` (Python 3.11, with torch, rasterio, geopandas, scikit-image, matplotlib, nbclient and ipykernel already installed).
   - Register it as a Jupyter kernel named `s2e-venv` if it isn't registered already.
   - Install with `.venv\Scripts\pip` only if something is missing (for example `scikit-learn`, `imagehash` or `seaborn`), and record each install in `decisions.md`.
   - Never install into the global Python.
3. **No network needed.** The notebook must run offline.
4. **Device:** use CUDA if `torch.cuda.is_available()`, otherwise CPU. Log the device, GPU name, torch version and the CPU thread count.
5. **Outputs go only to:**
   - `notebooks/dataset_verification.ipynb` (source)
   - `reports/verification/dataset_verification_executed.ipynb` (executed copy)
   - `reports/verification/` (figures, CSVs, JSON, Markdown)
6. **Privacy:** no personal data, Windows user paths or usernames in notebook outputs or reports. Print paths relative to the project root.
7. **Runtime:** the whole notebook must finish in **under 2 hours** on this machine.
   - Full-coverage checks (sections 1–4) touch **every** file.
   - The heavy training experiments (section 8) use bounded subsets and epochs, controlled by flags at the top: `FULL_SCAN=True`, `TRAIN_EPOCHS`, `MAX_TRAIN_CHIPS`.
8. **Parallel reads:** read rasters in parallel with at most 8 worker processes, using `concurrent.futures` with a `__main__`-safe helper module at `notebooks/verify_utils.py`. Windows needs this for multiprocessing from a notebook.

---

## 1. Notebook structure

Every check in sections 2–10 produces a row in a results table with these fields:
`check_id, section, description, status (PASS/WARN/FAIL), metric, threshold, evidence_path`.

Use these thresholds unless a section says otherwise:
- **FAIL:** the data is broken, inconsistent, misleading or unsafe to publish.
- **WARN:** a known limitation that must be stated in the README.
- **PASS:** otherwise.

Start the notebook with a short Markdown intro and a configuration cell. End it with the verdict (section 11).

---

## 2. Inventory and file integrity (every file)

- List all files in `upload\` with their counts and sizes by folder. Check the total is ≤ 15 GB and the file count matches what `reports/build_summary.md` claims (17,676).
- For each row of `chips`:
  - `pre_path`, `post_path`, `mask_path` and `preview_path` all exist.
  - `severity_path` exists exactly when hazard = wildfire, or follows whatever rule the README states.
- **Orphans:** list any file in `images/`, `masks/`, `masks_severity/` or `previews/` that isn't referenced in `chips`.
- **Fully decode every TIFF** with rasterio (read all bands) and every JPG with Pillow (`.load()`). Record any file that fails to open or decode.
- Find duplicate files by SHA-256 across all image files.
- Flag empty or zero-byte files.

---

## 3. Tables, schema and metadata

- Load every CSV and its Parquet twin. Assert they are equal: same columns, dtypes compatible, values equal, with floats compared at `rtol=1e-6`.
- **Primary keys are unique:** `events.event_id`, `scenes.scene_id` (or the composite key the table actually uses), `chips.chip_id`.
- **Foreign keys:**
  - every `chips.event_id` is in `events`
  - every `chips.pre_scene_id` and `chips.post_scene_id` is in `scenes`
  - every event marked as having chips actually has chips
  - `events.n_chips` and `events.n_pos_chips` match the counts in `chips`
- **Nulls:** compute the null rate per column. Flag columns that are 100 % null, and required fields that contain any nulls.
- **Value domains:**
  - hazard is in the documented set
  - `label_source` ∈ {cems, spectral_weak}
  - `label_quality` is in the documented set
  - `split` ∈ {train, val, test}
  - `geo_holdout` is boolean
  - lon is in [-180, 180] and lat in [-90, 90]
  - every fraction is in [0, 1]
  - `country_iso3` is a valid ISO code or `UNK`
- **`dataset-metadata.json`:**
  - it parses
  - title ≤ 50 chars and subtitle 20–80 chars
  - license = CC-BY-4.0
  - at least 5 keywords
  - every resource path exists
  - every column of every table is described, with no missing and no extra columns
  - the declared types match the real dtypes
  - check it with the installed `kaggle` package's offline validation if available, with no network calls
- **GeoJSON:** `event_aois.geojson` and `world_outline.geojson` load with geopandas, all geometries are valid (`is_valid`), the CRS is EPSG:4326, and the event_ids match `events`.
- **README consistency:** parse every number in `upload/README.md` (events, pairs, hazards, split counts, countries, size, CEMS share) and compare it with the values computed from the tables. Every mismatch is a FAIL. Also flag `TBD`, `TODO` and `XX`.

---

## 4. Raster checks (every chip pair)

For every chip, compute the following in parallel and save `reports/verification/raster_checks.csv`.
- pre and post have 11 bands, dtype uint16 and size 256×256. The mask is 1 band, uint8, 256×256.
- pre, post and mask have the same CRS and an identical transform (to 1e-9). The CRS matches `chips.epsg`, and the bounds match `bounds_*`.
- Band descriptions match `bands.csv` in order.
- Mask values ⊂ {0, 1, 255}. Severity values ⊂ {0, 1, 2, 3, 255}, plus whatever nodata value is documented.
- **Recompute from the files and compare with the table**, flagging any absolute difference over 0.005:
  - `change_frac` and `ignore_frac` from the mask
  - `pre_clear_frac` and `post_clear_frac` from the SCL band, using the invalid classes {0, 1, 3, 8, 9, 10}
- `is_positive` matches the rule: change_frac ≥ 0.01 is positive, and change_frac = 0 is negative.
- **Radiometry**, per band and per date:
  - min, max, median and p1/p99 over clear pixels
  - saturation rate (value 65535 or above the documented maximum)
  - the share of zero-valued pixels
  - B04 median between 100 and 6000 after accounting for `boa_offset`
  - compare the pre and post distributions for each hazard
- **Offset handling:** check that `pre_boa_offset` and `post_boa_offset` exist, and that applying them as the README describes gives plausible reflectance (median clear-land reflectance roughly 0.02–0.4).
- **Corrupt-looking images:**
  - a constant band
  - all bands identical
  - stripes (row or column standard deviation of 0 over more than 10 % of rows)
  - NaN or inf after conversion
- **Pre equals post:** if the pixel hashes match, or the mean absolute difference over clear pixels is below a tiny epsilon, the "after" image may be a duplicate of the "before" image. FAIL.
- **Near-duplicate chips:** perceptual hash (pHash) of each post RGB composite, with Hamming distance ≤ 4 across different chip_ids. List the pairs and check whether any cross splits.
- **Previews:** each preview is 768×256, and its left and right panels correlate (Pearson r ≥ 0.8 on a downsampled grey version) with an RGB composite rendered from the TIFFs. This catches previews swapped between chips.

---

## 5. Time and geography

- For every chip: `pre_date < event_start` (with the documented flood exception), `post_date ≥ event_start`, and all event dates fall in 2026-01-01..2026-11-30.
- `days_pre_to_event` and `days_event_to_post` match the recomputed values and fall within the hazard windows from `CODEX_PROMPT.md` §5.
- Each chip's centroid lies inside, or within 5 km of, its event's AOI geometry. Reproject correctly before measuring.
- Each chip's centroid falls in the event's country when checked against `world_outline.geojson`. Report the mismatch rate; border events are acceptable as a WARN.
- **Scenes:** pre and post platform ∈ {S2A, S2B, S2C}, and the MGRS tile is consistent with the chip location.
- **Maps:** a world map of events coloured by hazard, a world map of chips coloured by split, and histograms of chips per country and per month.

---

## 6. Label quality

- Recompute the dNBR wildfire mask and the ΔMNDWI flood mask with the exact README rules, then compare them with:
  - the stored weak masks. These should agree almost exactly (IoU ≥ 0.98 on weak-labelled chips), or the README rule is wrong.
  - the CEMS expert masks. Report IoU and F1 per hazard. This is the real measure of how hard the task is.
- **Weak vs expert agreement:** for events that have both kinds of data, compare the weak-rule mask with the CEMS mask.
- Recompute `baseline_iou_vs_label` and compare it with the table.
- **`label_quality` rules:**
  - `date_mismatch` exactly when `label_date_gap_days` > 5
  - `suspect` events have a mean baseline IoU < 0.05
  - report the counts
- **Severity masks:** class 3 (high) pixels must also be change = 1 in the binary mask, and the severity classes must follow the dNBR thresholds.
- **Class balance:** pixel-level change share per hazard, per label_source and per split. Also chip-level positive/negative ratios.
- **Visual galleries** (PNG, saved to `reports/verification/gallery_*.png`):
  - 24 random pairs per hazard (pre RGB | post RGB | mask overlay | false colour SWIR-NIR-Red)
  - the 24 worst label/baseline disagreements
  - 12 `suspect` chips
  - 12 highest-cloud retained chips
  - 12 negatives
- **Automated sanity on CEMS masks:** the change pixels should show the expected spectral shift.
  - Burnt areas: NBR drops from pre to post.
  - Flooded areas: MNDWI rises.
  - Report the share of expert chips where the median shift inside the mask has the expected sign. Below 70 % is a WARN; below 50 % is a FAIL.

---

## 7. Splits and leakage

- No `event_id` appears in more than one split.
- Split shares by chip count are within ±5 % of 70/15/15. Show the hazard and label_source mix per split.
- **Spatial leakage:** for every chip in val or test, find the distance to the nearest train chip using a BallTree on lat/lon with the haversine metric.
  - Report the share of chips within 2.56 km (overlapping windows) and within 10 km.
  - Any overlapping window across splits is a FAIL; within 10 km is a WARN with the count.
- **Temporal leakage:** report the share of train and test events from the same country and month.
- **geo_holdout:** check it is exactly the documented continent (South America), and its share of chips (README says 8.9 %).

---

## 8. Usability experiments

Use a PyTorch `Dataset` written inside `verify_utils.py`. It reads the pre/post/mask GeoTIFFs, picks bands, applies the boa offset/scale as documented, normalises with train-only per-band statistics, and maps mask 255 to ignore.

Run every experiment with seed 42, and repeat the trained model with 3 seeds (42, 43, 44) to report mean ± std. Results go to `reports/verification/experiments.csv` with columns:
`experiment, train_set, eval_set, hazard, metric, value, std, n_chips, runtime_s`.

| # | Experiment | Purpose |
|---|---|---|
| E0 | **Loader benchmark**: chips per second for a DataLoader with num_workers 0/2/4, and RAM per batch | Usability on Kaggle |
| E1 | **Trivial baselines** on test: all-zero mask, all-one mask, and a random mask at the train positive rate | Floors that any model must beat |
| E2 | **Spectral baselines** (dNBR, ΔMNDWI, the hazard-appropriate rule) on test, split into **expert-labelled test** and **weak-labelled test** | Shows weak-label circularity |
| E3 | **Pixel classifier**: logistic regression and a random forest (scikit-learn, 200k sampled train pixels) on the 12 features pre bands, post bands and their differences | A cheap learned baseline |
| E4 | **Siamese U-Net** (shared encoder, 6 bands B02,B03,B04,B08,B11,B12, full 256 px, Dice + BCE loss, ignore 255, AdamW). Run 25 epochs on GPU, or a smaller documented setting on CPU, with early stopping on val IoU | The main benchmark. Report IoU/F1/precision/recall per hazard and separately on expert-only test chips |
| E5 | **Weak → expert transfer**: train only on spectral_weak chips, evaluate on CEMS test chips; compare with training on all chips | Are weak labels useful? |
| E6 | **Geo hold-out**: train on `geo_holdout=false` train chips, evaluate on geo-holdout chips vs in-distribution test | Domain shift |
| E7 | **Chip-level hazard classification**: a small CNN or ResNet18 (6-channel stem) on post-minus-pre features. Report accuracy, macro-F1 and a confusion matrix | The second advertised task |
| E8 | **Learning curve**: E4 trained on 10 %, 25 %, 50 % and 100 % of train (1 seed each, fewer epochs) | Is the data size meaningful? |
| E9 | **Label-noise probe**: per-chip loss of the E4 model. List the top 50 highest-loss train chips with gallery images, and check whether they concentrate in `suspect` or `weak` chips | Finds bad labels |

Pass criteria for usability:
- E4 must beat E1 on all hazards, and beat E3 on expert-only test IoU. Otherwise WARN, with an explanation.
- A model IoU of exactly 0.0 is a FAIL of the training setup: debug and rerun before concluding.
- **Recommended README benchmark numbers:** write the real E2, E4 and E7 numbers into `reports/verification/recommended_benchmark_table.md`, ready to replace the current README table. That table shows Siamese IoU 0.0 from a 2-epoch CPU quick run. **Do not edit the README yourself.**

---

## 9. Starter notebook check

- Copy `notebooks/starter_notebook.ipynb` to `reports/verification/starter_check/`.
- Execute it there with nbclient on the `s2e-venv` kernel, with `QUICK=True`, against `upload\`.
- Check that:
  - it completes
  - it has no errors
  - its auto-detected data path logic works
  - it uses no internet
  - the runtime is recorded
  - its output contains no personal paths or emails
- Simulate the Kaggle path: create a temporary symlink or junction such as `reports/verification/kaggle_sim/input/sentinel2-disaster-change-2026` → `upload`. If junctions aren't allowed, use a config variable instead. Then confirm the notebook's path detection would pick it up.
- Report the model IoU the starter notebook reaches. If it is 0.0, explain why in `fix_list.md`: wrong positive class, label-ignore handling, too few epochs, or input size.

---

## 10. Publishability: privacy, licensing, docs

- **Privacy scan** over every text file in `upload\` (CSV, JSON, MD, GeoJSON) and all notebook outputs:
  - emails
  - `C:\Users`
  - the OS username found via `os.getlogin()` (compare against it, but never print it)
  - `token`, `apikey`, `password`, `secret`
- For TIFFs and JPGs, scan metadata and tags only (GDAL tags, EXIF), not compressed pixel bytes. Codex already handled byte-level false positives during the build; just confirm `reports/privacy_reencoding.json` exists and says the pixels are unchanged.
- `source.zip`: list its contents, and assert it excludes `.venv`, `cache`, `raw`, `work` and logs, and has no secrets or emails.
- **Attribution:** every row of `chips` has non-empty `attribution` with the Sentinel text, and every CEMS row also has the CEMS text. `LICENSES.md` contains both texts.
- **README completeness:** it has a summary, file guide, band table, mask legend, label method, limitations, splits, benchmark, sources and license, and the sections render as valid Markdown.
- **Kaggle usability checklist:** title, subtitle, description, license, at least 5 tags, a cover image at `reports/cover.png` of at least 1200×600 (check the size), column descriptions, file descriptions, and provenance text.

---

## 11. Verdict and outputs

The final notebook section writes:
- `reports/verification/checks.csv`: every check with its status.
- `reports/verification/publish_readiness.json`, in this shape:
  `{"verdict": "READY" | "READY_WITH_WARNINGS" | "NOT_READY", "n_pass":…, "n_warn":…, "n_fail":…, "blocking_issues":[…], "warnings":[…], "key_numbers":{…}, "benchmark":{…}, "runtime_minutes":…}`
  - Any FAIL makes the verdict NOT_READY.
  - Only WARNs make it READY_WITH_WARNINGS.
- `reports/verification/verification_report.md`: a 1–2 page human summary with the verdict first, then blocking issues, warnings, key numbers, the benchmark table, and links to the galleries.
- `reports/verification/fix_list.md`: each problem, its severity, the exact proposed fix (file, column, rule), and whether it needs a rebuild or only a metadata or README edit.
- The read-only manifest comparison result from §0.1.

---

## 12. Order of work

1. Write `notebooks/verify_utils.py` and the notebook skeleton. Run sections 2–3 on a 100-chip sample to debug.
2. Run sections 2–7 with `FULL_SCAN=True`.
3. Run section 8: E0–E3 first, then E4 with a quick 2-epoch smoke test, then the full E4–E9.
4. Run sections 9–11.
5. Execute the whole notebook top to bottom once more from a fresh kernel, without reusing cached results except the documented raster-check cache, and save the executed copy.
6. Print a final message containing only:
   - the verdict
   - the pass/warn/fail counts
   - the top blocking issues and warnings (max 10 lines)
   - the E4 test IoU per hazard (all and expert-only)
   - the total runtime
   - confirmation that `upload\` is unchanged
