# Kaggle publication decisions (2 Dec 2026)

## Access and target
- No Kaggle API credentials are reachable from the automation environment, and its network blocks Google Cloud Storage (where Kaggle uploads go). Publication therefore uses the account's existing signed-in browser session in the Claude desktop app's built-in browser (account `gourabroy553`, confirmed on the Kaggle settings page).
- `gourabroy553/sentinel2-disaster-change-2026` did not exist (404 while signed in), so this is a new dataset, version 1. No existing dataset was overwritten.
- The Windows file picker inside the Claude app cannot be automated, so the owner selected the 7.47 GB transport zip once. Every other step was done through the browser session.

## Transport
- Kaggle's web uploader accepts files but not folders. A test on a tiny private dataset (`s2e-ziptest-temporary`, created and then deleted within minutes) showed that an uploaded zip is unpacked with its nested folders (`images/pre/...`, `masks/...`) intact and that Parquet stays Parquet. The real upload is a single zip with paths relative to the dataset root.
- Images, previews, Parquet and source.zip are STORED in the zip (no recompression). Text tables and GeoJSON are DEFLATEd, which is lossless. Users see the extracted files.
- `dataset-metadata.json` is not in the payload. Its title, subtitle, licence, keywords, description and all file and column descriptions are applied as Kaggle page settings instead. This matches how the official CLI treats that file. `upload/README.md` is replaced in the payload by the synchronized public README (`staging/README.md`). All other 17,674 files are byte-identical to `upload/`.
- The FUSE mount used for automation returned intermittent short reads (651 files truncated on the first attempt). The first zip was discarded. The final builder (`build_transport2.py`) stores a file only after two complete reads of the full on-disk size with identical SHA-256. Unstable files are retried in later passes.
- Verification (`verify_transport2.py`):
  - 17,675 entries, exactly the expected set
  - every size equals the on-disk size recorded after the README update
  - every entry's SHA-256 read back from the zip equals the payload manifest
  - all 513 SHA-256 values recorded during the dataset verification match
  - `source.zip` matches the hash in `reports/readme_update/validation.json`

## Page
- The URL slug comes from the title at creation time, so the dataset was created as "Sentinel2 Disaster Change 2026" (slug `sentinel2-disaster-change-2026`) and then retitled "Sentinel-2 Disaster Change 2026".
- The public description equals the staged README. It was rewritten in plain prose from the verified README, with every figure re-read from the tables. All nine verification warning categories and the other caveats are kept.
- Scene provenance is stated precisely: every retained scene came from Planetary Computer, with Earth Search as the configured primary.
- The cover is `reports/cover.png` (1200 × 600), re-encoded as JPEG for upload. It is a page image, not a data file.
- Licence CC BY 4.0. Update frequency: never (one-time snapshot).

## Notebook
- `notebook/sentinel2-disaster-change-2026-first-look.ipynb` is a new, short notebook written from a copy of the starter notebook. The original starter is unchanged.
- It searches `/kaggle/input` for `chips.parquet` instead of assuming one mount layout. It shows a clean expert test pair, reflectance conversion, mask and ignore handling, split and flag selection, and a 24-pair spectral demo. The verified benchmark is quoted and labelled as not reproduced.
- Local CPU check (sandbox Python, no PyTorch): 0 errors, about 5 s. The optional PyTorch cell falls back cleanly; on Kaggle PyTorch is preinstalled.

## Findings during publication
- Kaggle unpacked the nested `source.zip` into `source/`: 30 files, exactly the archive's members with identical sizes (and hashes; see the remote integrity check). Web uploads cannot keep an archive packed, so the description lists `source/` and explains this. Remote file count: 17,704 = 17,674 payload files + 30 source members.
- After processing, Kaggle's own listing of all 17,704 paths and byte sizes gives a digest identical to the local expectation (`f4a199a2…e848`).
- Mount path in notebooks: `/kaggle/input/datasets/gourabroy553/sentinel2-disaster-change-2026`. The loading example in the description was corrected.
- The `README.md` file inside version 1 still contains the two pre-correction details (`source.zip` row, old mount path). A second temporary test dataset (`s2e-readme-test-temporary`, created and deleted) showed that a web-created new version re-extracts the previously uploaded zip into a folder named after the zip, which would move every file and break all relative paths. A README-only version 2 was therefore not made. The README file's Kaggle description says the page description is the maintained copy and states both corrections.
- The page description is in `public_description_as_published.md`.
- Column descriptions (184 columns across 10 tables) and file descriptions come from `upload/dataset-metadata.json`. Three column texts that were generic in the metadata were made specific: bands.name, world_outline.geometry, events.name.
- Companion notebook: https://www.kaggle.com/code/gourabroy553/sentinel-2-disaster-change-2026-first-look. Version 1 ran on Kaggle in 49.4 s with internet off on the default CPU session. It produced 0 errors and 1 figure, and its outputs match the local CPU check (same example pair EV2026_0057_1893_242, demo IoU 0.464 on 24 expert pairs, PyTorch cell OK).

## Final state (2 Dec 2026, about 20:15 Paris)
- Dataset `gourabroy553/sentinel2-disaster-change-2026`, version 1, made PUBLIC (UpdateDatasetPrivacy isPrivate=false). An anonymous request returns the page and its metadata.
- An anonymous check of the public description found every key figure, the benchmark values and all limitation categories. It found no personal paths, email or tool names.
- Companion notebook made PUBLIC (Kaggle's default Apache 2.0 notebook licence). The integrity-check notebook `s2e-publication-integrity-check` stays PRIVATE (404 to anonymous visitors).
- Full remote content check: SHA-256 of every one of the 17,704 mounted files matches the local expectation (see remote_verification.json).
- Unresolved: the cover image. Uploading `reports/cover.png` needs a file chosen in Kaggle's "Edit Dataset Image" dialog. The automation cannot operate the Windows file picker, and no browser with direct file upload was connected. The dataset currently shows Kaggle's default cover.
- Local leftovers inside the project (not uploaded): `transport/sentinel2-disaster-change-2026.zip` (7.47 GB), an emptied `_speedtest.bin`, `ziptest/` files, the first-pass `progress*.json` and `verify*` state files. Deletion was not requested and the mount blocks deletes.
