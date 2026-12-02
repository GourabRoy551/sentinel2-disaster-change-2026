# Build summary

Events with chips: 317; catalog rows: 400; pairs: 3850; countries: 134.

Hazards: {'wildfire': 2260, 'flood': 1505, 'storm': 70, 'volcano': 15}.

Labels: {'spectral_weak': 2341, 'cems': 1509}.

Size: 7.4991 GB; files: 17676; elapsed build wall time including resumes: 17.39 hours.

Targets: {'events >=150': True, 'chips >=4000': False, 'CEMS chips >=40%': False, 'countries >=25': True, 'flood chips >=1000': True, 'wildfire chips >=1000': True}.

Notebook: 11.8 seconds; 2 epochs, 52 evaluated test chips.

Shortfalls: eligible 2026 source events, mapped AOI coverage, retained cloud/radiometry-valid windows and country/hazard caps constrain the available samples. Per-event chip budgets and all quality thresholds were preserved. Catalog exclusions and candidate failure CSV record the specific unavailable cases. A small quick build deliberately does not meet full volume targets.

Splits by hazard:
split     test  train  val
hazard                    
flood      229   1049  227
storm       10     49   11
volcano      0     15    0
wildfire   339   1582  339

Failures: see reports/chip_failures.csv. Decisions: reports/decisions.md. No publishing or Kaggle upload was performed.
