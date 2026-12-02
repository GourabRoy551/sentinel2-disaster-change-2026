# Verified README update

Updated the local package after the user's explicit authorization. Nothing was published or uploaded to Kaggle.

## Changes

- Replaced the obsolete two-epoch starter score table in README.md and upload/README.md with the final verified IoU and F1 tables, separating all-label and expert-only cohorts. Added classification accuracy/macro-F1 and logistic-regression/random-forest comparisons.
- Documented the exact CPU training bounds, six bands, full image size, three seeds, validation-only checkpoint/threshold selection, pixel-pooled metrics, evaluation cohort counts and measured runtime. Deterministic spectral baselines and three-seed variation are explained.
- Documented all nine remaining warning categories and their measured counts, plus class imbalance, missing hazard/test coverage, weak-label circularity, date/suspect flags, severity semantics, original collection shortfalls, resolution and sampling limits. Retained the existing cutoff-censoring explanation and source attribution. The starter's zero QUICK IoU is disclosed as a separate demonstration limitation.
- Synchronized dataset-metadata.json description with the README; every other metadata field is unchanged.
- Updated src/package.py to select src/verified_readme.py for the exact audited chips/events metadata hashes. Other metadata snapshots and quick fixtures do not inherit these measured results. Both source archives now include that module and match current source files; the only changed prior archive member is src/package.py.
- Preserved the previous documentation and archives in before/. Exact source/README edits: changes.diff. Before/after SHA-256 values and file manifests: validation.json, manifest_before.json and manifest_after.json.

## Validation and scope

- All eight relevant existing acceptance checks passed, covering full/quick privacy, metadata, README contents and source archive consistency: acceptance_tests.log. The remaining 24 artifact tests were deliberately deselected because no data or model code changed.
- All 18 additional documentation/evidence checks passed: every benchmark table cell matches the recommended verified table; classification and pixel-comparison figures match experiments.csv; all nine warning categories are covered; Markdown renders into three well-formed tables; local links resolve; descriptions and archive contents agree.
- Exhaustive SHA-256 comparison confirmed all 17,673 other files in upload/ are identical to the rebuilt verified snapshot, including imagery, masks, tables, previews and licensing. No data build, split change or model retraining occurred. The quick package changes only in source.zip.
- Final local package: 17,676 files, 7.499174241 GB. Only upload/README.md, upload/dataset-metadata.json and upload/source.zip changed inside the full package. Root README.md, the documentation generator and the quick source archive were updated to stay consistent.
- Earlier verification reports/notebooks/manifests remain historical evidence of the completed pre-edit verification, with READY_WITH_WARNINGS, 58 PASS, 9 WARN, 0 FAIL. This later documentation revision does not recompute or relabel those findings; its current evidence is in reports/readme_update/validation.json. Benchmark numbers and all underlying data are unchanged.

The two prompt files, original starter notebook and verification implementation are unchanged. No Kaggle publishing or upload was performed.
