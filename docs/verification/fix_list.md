# Proposed fixes — dataset remains untouched

## I06 — WARN
Exact image-file hashes inventoried (identical empty masks may be legitimate)

Targets: upload/README.md (repeated unchanged-mask files); evidence lists every duplicate file.

Explain repeated empty mask encodings; inspect repeated imagery separately.

Scope: metadata/README. Evidence: reports/verification/duplicate_files.csv

## R05 — WARN
Clear-land reflectance and offset-corrected red medians are plausible

Targets: upload/README.md, Files and bands calibration note; chips.pre_boa_offset/post_boa_offset and pre_offset/post_offset remain authoritative.

State that builder sanity checks used raw DN; document physical dark-water/land ranges instead of claiming universal corrected-DN bounds.

Scope: metadata/README. Evidence: reports/verification/radiometry.csv

## R06 — WARN
Constant/striped/saturated-looking imagery is identified

Targets: upload/images/pre and images/post, only evidence-listed chips after visual/source review; upload/README.md for valid homogeneous cases.

Inspect flagged chips and state valid homogeneous-water exceptions; rebuild only confirmed corrupt imagery.

Scope: review/rebuild if confirmed. Evidence: reports/verification/radiometry.csv

## G04 — WARN
Country-centroid mismatches quantified against coarse world outline

Targets: upload/events.csv / events.parquet country_iso3/country_name, only verified geocoding errors; upload/README.md for border/coast limitations.

Document coarse-boundary and cross-border AOI effects; correct clear non-border country errors.

Scope: metadata/README. Evidence: reports/verification/country_checks.csv

## S03 — WARN
Nearby train/evaluation chips within 10 km are disclosed

Targets: upload/README.md Splits; a stronger split would change chips.split and all event-wise assignments together.

Document residual local correlation or use spatial-grouped splits.

Scope: metadata/README. Evidence: reports/verification/nearest_train_distances.csv

## S04 — WARN
Country/month coincidence is quantified

Targets: upload/README.md Splits; temporal_proximity.json quantifies shared country/month events.

Disclose country/month correlation or use stronger temporal/geographic splits.

Scope: metadata/README. Evidence: reports/verification/temporal_proximity.json

## E04B — WARN
Siamese beats trivial floors for every represented hazard and E3 expert IoU

Targets: upload/README.md benchmark claims; replace with recommended_benchmark_table.md and disclose E1/E3 comparisons.

Disclose bounded CPU settings and comparative performance; tune on validation or train a larger benchmark before making superiority claims.

Scope: README benchmark. Evidence: reports/verification/usability_comparison.json

## E07 — WARN
Six-channel difference CNN classification evaluated with confusion matrices

Targets: upload/README.md classification task/benchmark; disclose absent test classes from classification_coverage.json.

State that classes absent from test cannot have measured generalization performance.

Scope: metadata/README. Evidence: reports/verification/classification_coverage.json

## N03 — WARN
Starter reaches a useful nonzero model score

Targets: notebooks/starter_notebook.ipynb and upload/README.md Starter benchmark, only in a separately authorized future revision.

Replace 2-epoch 64-pixel QUICK benchmark with the independent E4 results. Positive class is mask==1 and ignore 255 is handled correctly. The likely collapse factors are too few epochs, reduced input size, sparse labels, unweighted BCE and an uncalibrated 0.5 threshold.

Scope: starter/README benchmark. Evidence: reports/verification/starter_check/metrics.json
