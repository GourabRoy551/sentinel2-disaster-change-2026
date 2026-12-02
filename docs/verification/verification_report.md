# READY_WITH_WARNINGS

58 PASS, 9 WARN, 0 FAIL. Full coverage: 3,850 pairs, 317 events with chips, 17,676 files. Runtime 35.5 minutes. upload/ unchanged: True.

## Blocking issues
- None.

## Warnings
- I06: 76 image files belong to exact-hash duplicate groups, including legitimate repeated unchanged masks; review imagery separately.
- R05: 64 date/chip red medians fall outside the coarse corrected-DN range; 0.7% of clear-land medians fall outside 0.02-0.4 reflectance. Dark-water exceptions need interpretation, not automatic deletion.
- R06: Image-review flags: 0 constant bands, 10 stripe-like bands, 0 all-band-identical images; maximum saturated-pixel share 0.000%.
- G04: 406 chip-country comparisons (10.5%) disagree with the coarse world outline; inspect border/coast and geocoding cases.
- S03: 9 validation/test chips (0.8%) lie within 10 km of training chips; no positive-area footprint overlap was found.
- S04: 21 test events (23.1%) share a country/month with training events.
- E04B: Full expert test IoU: Siamese 0.4728, best pixel classifier 0.5283; trivial-floor failures: storm.
- E07: Absent test classes: landslide, volcano. Classification macro-F1 covers represented test classes only.
- N03: Starter QUICK model IoU is zero for flood, storm, wildfire; it uses 2 epochs and 64-pixel inputs. Positive-class and ignore handling are correct; replace the demonstration benchmark.

## Key numbers
134 countries/territories; 1,509 expert-labelled pairs (39.2%); 344 South America holdout pairs. Every raster decoded successfully. No positive-area train/evaluation footprint overlap was found. Privacy and source-attribution checks passed.
The top-50 loss review contains 84.0% weak labels versus 52.1% across training, and 0.0% suspect labels versus 0.0%. Only 2 of those 50 were used in the bounded fit; high loss alone does not establish annotation error.

## Benchmarks

Bounded independent CPU/GPU verification: 192 training chips, full 256-pixel inputs, up to 10 epochs, three seeds. Values are pooled pixel IoU, mean ± sample standard deviation; expert and weak labels remain separate.

| Hazard | Spectral all | Spectral expert | Siamese all | Siamese expert |
|---|---:|---:|---:|---:|
|all|0.9068 ± 0.0000|0.5296 ± 0.0000|0.4840 ± 0.0103|0.4728 ± 0.0123|
|flood|0.8524 ± 0.0000|0.4164 ± 0.0000|0.2782 ± 0.0153|0.3036 ± 0.0334|
|wildfire|0.9162 ± 0.0000|0.5538 ± 0.0000|0.5090 ± 0.0138|0.5196 ± 0.0153|
|storm|0.2687 ± 0.0000|0.2687 ± 0.0000|0.0198 ± 0.0267|0.0198 ± 0.0267|
|landslide|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|
|volcano|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|

| Hazard | Spectral all F1 | Spectral expert F1 | Siamese all F1 | Siamese expert F1 |
|---|---:|---:|---:|---:|
|all|0.9511 ± 0.0000|0.6925 ± 0.0000|0.6523 ± 0.0094|0.6420 ± 0.0113|
|flood|0.9203 ± 0.0000|0.5879 ± 0.0000|0.4351 ± 0.0189|0.4651 ± 0.0388|
|wildfire|0.9563 ± 0.0000|0.7128 ± 0.0000|0.6745 ± 0.0121|0.6838 ± 0.0132|
|storm|0.4235 ± 0.0000|0.4235 ± 0.0000|0.0379 ± 0.0506|0.0379 ± 0.0506|
|landslide|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|
|volcano|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|

E7 classification accuracy: 0.6240 ± 0.0565; macro-F1: 0.4636 ± 0.0394.

Weak spectral scores measure rule reproduction, not independent expert agreement. E3 uses 200,000 train pixels and evaluates every test chip, with the same full expert cohort as E4. Learning curves use fractions of the bounded training pool. See experiments.csv and training_runs.json for exact scopes, seeds and runtimes.

## Visual evidence

[Random hazard galleries](gallery_wildfire.png), [worst disagreements](gallery_worst_disagreements.png), [highest losses](gallery_high_loss_1.png), [world map](chips_world_map.png). Exact evidence and proposed changes are in checks.csv and fix_list.md. No fixes were applied to the dataset.