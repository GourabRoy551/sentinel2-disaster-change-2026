# Recommended replacement benchmark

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