This dataset pairs Sentinel-2 images taken before and after natural disasters in 2026 with masks showing which pixels changed. It contains **3,850 before/after pairs from 317 events**, mostly wildfires and floods, with a few storms and volcanic eruptions. Each pair covers a 2.56 × 2.56 km square (256 × 256 pixels at 10 m). You can use it to train and test change-detection models, to classify which hazard a scene shows, or to compare learned models against simple spectral indices such as dNBR and MNDWI.

Some of the labels are drawn by experts and some are generated from spectral rules, and the files say which is which. This difference matters for evaluation, so please read the label section before reporting scores.

A companion notebook shows how to load a pair, convert it to reflectance, display the mask and select expert-labelled test samples: **[Sentinel-2 Disaster Change 2026: first look](https://www.kaggle.com/code/gourabroy553/sentinel-2-disaster-change-2026-first-look)**.

## What is in the snapshot

- **Events:** the catalog lists 400 events, 317 of which have at least one retained pair. The others are kept for transparency, with the reason they produced no data. Retained events start between 2026-01-01 and 2026-11-07, and the observation window closes on 2026-11-30.
- **Geography:** 134 countries and territories with a known ISO code. A few events without a reliable code are marked `UNK`.
- **Hazards:** 2,260 wildfire pairs, 1,505 flood, 70 storm and 15 volcano. There are no landslide pairs.
- **Labels:** 1,509 pairs (39.2%) use expert flood and burn polygons from the Copernicus Emergency Management Service (CEMS). The other 2,341 pairs (60.8%) use weak labels computed from spectral indices.
- **Splits:** 2,695 train, 577 validation and 578 test pairs. Every event belongs to exactly one split.
- **Positive vs negative:** 2,781 pairs contain at least 1% changed pixels. The other 1,069 are negatives with no changed pixels.
- **Size:** about 7.5 GB in 17,704 files (including the 30 files in `source/`).

Events come from the public CEMS Rapid Mapping, GDACS and NASA EONET catalogues. For each event, the clearest Sentinel-2 Level-2A scenes before and after the event were selected using the scene classification layer. Only windows that intersect the event area were read. A pair was discarded if more than 20% of its pixels were invalid on either date.

## Files

| Path | Contents |
|---|---|
| `images/pre/<chip_id>.tif` | Pre-event image, 11 bands, uint16, GeoTIFF with CRS and transform |
| `images/post/<chip_id>.tif` | Post-event image on exactly the same grid |
| `masks/<chip_id>.tif` | Binary change mask, uint8 |
| `masks_severity/<chip_id>.tif` | Four-class burn severity for wildfire pairs only (2,260 files) |
| `previews/<chip_id>.jpg` | 768 × 256 strip: before, after, and mask overlay |
| `chips.csv` / `.parquet` | One row per pair: event, hazard, dates, scenes, bounds, label source and quality, split, file paths, attribution |
| `events.csv` / `.parquet` | Event catalog, including events without retained pairs (`events.parquet` is GeoParquet) |
| `scenes.csv` / `.parquet` | Sentinel-2 scenes used, with platform, tile, date, scale and offset |
| `bands.csv` / `.parquet` | Channel order and resampling notes |
| `daily_counts.csv` / `.parquet` | Monthly event and pair counts by hazard |
| `event_aois.geojson` | Event search areas in EPSG:4326 |
| `world_outline.geojson` | Public-domain Natural Earth outline for offline maps |
| `LICENSES.md` | Source terms and attribution |
| `source/` | The builder code, pinned requirements and tests used to create the snapshot (the contents of the original `source.zip`, which Kaggle unpacks on upload) |

Every pair is indexed in `chips.csv`. Use its `pre_path`, `post_path`, `mask_path`, `severity_path` and `preview_path` columns rather than building file names yourself.

### Channels

All channels are stored on the same 10 m grid. The 20 m bands were resampled bilinearly; SCL was resampled with nearest neighbour.

| Index | Band | Wavelength (µm) | Native resolution (m) |
|---:|---|---:|---:|
| 1 | B02 blue | 0.490 | 10 |
| 2 | B03 green | 0.560 | 10 |
| 3 | B04 red | 0.665 | 10 |
| 4 | B08 NIR | 0.842 | 10 |
| 5 | B05 red edge | 0.705 | 20 |
| 6 | B06 red edge | 0.740 | 20 |
| 7 | B07 red edge | 0.783 | 20 |
| 8 | B8A narrow NIR | 0.865 | 20 |
| 9 | B11 SWIR | 1.610 | 20 |
| 10 | B12 SWIR | 2.190 | 20 |
| 11 | SCL | categorical | 20 |

SCL is the Sentinel-2 scene classification layer (clouds, shadows, water, vegetation and so on). It is a category code, not a reflectance value, so don't normalise it together with the spectral bands.

### Converting to reflectance

The spectral bands are stored as the original digital numbers (DN). Every scene in this snapshot uses reflectance = DN × 0.0001 − 0.1, which corresponds to a BOA offset of −1000 DN. The scale and offset are still recorded per scene in `chips.csv` (`pre_scale`, `pre_offset`, `post_scale`, `post_offset`, and the `*_boa_offset` columns) and in `scenes.csv`. Apply them before computing indices. NBR or MNDWI computed on raw DN will be wrong.

### Masks

- `0` = unchanged
- `1` = changed (flooded, burnt, or the hazard's mapped effect)
- `255` = ignore: invalid on either date, or outside the mapped area

Exclude 255 from losses and metrics.

The wildfire severity masks follow the binary mask. Where the binary mask is 1, severity is based on dNBR: 0 below 0.1, 1 for 0.1–0.27, 2 for 0.27–0.66 and 3 for 0.66 and above. Where the binary mask is 0, severity is 0, and where it is 255, severity is 255. High severity is therefore always a subset of the binary change area. Severity 0 can mean either "inside the change area but no spectral burn detected" or "outside it".

### Loading example

```python
import pandas as pd, rasterio, numpy as np

root = "/kaggle/input/datasets/gourabroy553/sentinel2-disaster-change-2026"   # path when the dataset is attached to a Kaggle notebook
chips = pd.read_parquet(f"{root}/chips.parquet")
row = chips[(chips.split == "test") & (chips.label_source == "cems")].iloc[0]

with rasterio.open(f"{root}/{row.pre_path}") as src:
    pre = src.read().astype("float32")
with rasterio.open(f"{root}/{row.post_path}") as src:
    post = src.read().astype("float32")
with rasterio.open(f"{root}/{row.mask_path}") as src:
    mask = src.read(1)

pre_refl = pre[:10] * row.pre_scale + row.pre_offset     # bands 1-10, SCL excluded
post_refl = post[:10] * row.post_scale + row.post_offset
valid = mask != 255
print(pre.shape, mask.shape, np.unique(mask), valid.mean())
```

## How the labels were made

**Expert labels (CEMS).** Observed-event polygons from public CEMS Rapid Mapping products (flooded area, burnt area and similar) were rasterised at pixel centres. Permanent water and modelled layers were not used. Each expert pair records its CEMS product ID, the sensor, and the date of the image the polygon was drawn from. The polygons can come from a different satellite or date than the Sentinel-2 post image, so they are good evidence but not pixel-perfect Sentinel-2 truth.

**Weak labels (spectral).** Where no CEMS product exists:
- **Wildfire:** a pixel is marked burnt when the offset-corrected dNBR is at least 0.27.
- **Flood:** a pixel is marked flooded when post-event MNDWI is above 0 and pre-event MNDWI is at or below 0.

A 3 × 3 morphological opening and a 20-pixel minimum blob size remove small noise. These labels are automatic and were not reviewed by hand.

**Quality flags.** These flags are independent of each other:
- `is_date_mismatch`: true when the CEMS image date and the Sentinel-2 post image are more than five days apart (355 pairs).
- `is_suspect`: true when the event's average agreement between label and spectral baseline is below an IoU of 0.05 (14 pairs, seven of which are also date mismatches).
- `label_quality`: a single summary value (`expert`, `weak`, `date_mismatch` or `suspect`). When both conditions apply, `date_mismatch` wins. Use the two boolean flags if you need both.
- `label_source`: always records where the label came from.

**Event dates.** Event end dates are capped at the 2026-11-30 cutoff, and `event_end_censored` marks where this happened. The original reported end is kept in `source_event_end`. A censored end only means observation stopped, not that the event was over.

## Splits

Splits are made by event, with seed 42, aiming for 70/15/15 by pair count while balancing hazards. No event appears in more than one split, and repeated windows across overlapping events were removed. The `geo_holdout` column marks every South America pair (344 pairs, 8.9%). This is a separate domain-shift experiment, not a fourth split: train and validate on `geo_holdout == False`, then test on the held-out region.

Event-wise splitting does not make the splits fully independent. Nine validation or test pairs (0.8%) lie within 10 km of a training pair. 21 test events (23.1%) share a country and month with a training event. Group by region or time yourself if your evaluation needs stronger independence.

## Verified benchmark

These results come from an independent verification of this exact snapshot. They are reference baselines, not state-of-the-art numbers.

The main model is a small shared-encoder Siamese U-Net on six bands (B02, B03, B04, B08, B11, B12) at full 256 × 256 resolution. To keep the check practical, it was trained on CPU with a **bounded configuration**:
- 192 of the 2,695 training pairs, stratified by hazard, label source and positive/negative
- up to 64 validation pairs
- at most ten epochs
- Dice plus positive-weighted BCE loss, ignoring 255
- AdamW (learning rate 0.002, weight decay 0.0001), batch size four
- checkpoint and threshold chosen on validation IoU only

It does not use all the available training data. Each value is the mean ± sample standard deviation over three model seeds (42, 43, 44).

Evaluation covers all 578 test pairs: 102 with expert labels (22 flood, 70 wildfire, 10 storm) and 476 with weak labels. IoU and F1 pool pixel counts within each group. "All" and "expert" are two evaluation groups for the same trained models. The spectral rule is deterministic, so its standard deviation is zero. It uses dNBR for wildfire and MNDWI change for flood and storm.

**Test IoU**

| Hazard | Spectral rule, all | Spectral rule, expert | Siamese U-Net, all | Siamese U-Net, expert |
|---|---:|---:|---:|---:|
| all | 0.9068 ± 0.0000 | 0.5296 ± 0.0000 | 0.4840 ± 0.0103 | 0.4728 ± 0.0123 |
| flood | 0.8524 ± 0.0000 | 0.4164 ± 0.0000 | 0.2782 ± 0.0153 | 0.3036 ± 0.0334 |
| wildfire | 0.9162 ± 0.0000 | 0.5538 ± 0.0000 | 0.5090 ± 0.0138 | 0.5196 ± 0.0153 |
| storm | 0.2687 ± 0.0000 | 0.2687 ± 0.0000 | 0.0198 ± 0.0267 | 0.0198 ± 0.0267 |
| landslide | no test pairs | no test pairs | no test pairs | no test pairs |
| volcano | no test pairs | no test pairs | no test pairs | no test pairs |

**Test F1**

| Hazard | Spectral rule, all | Spectral rule, expert | Siamese U-Net, all | Siamese U-Net, expert |
|---|---:|---:|---:|---:|
| all | 0.9511 ± 0.0000 | 0.6925 ± 0.0000 | 0.6523 ± 0.0094 | 0.6420 ± 0.0113 |
| flood | 0.9203 ± 0.0000 | 0.5879 ± 0.0000 | 0.4351 ± 0.0189 | 0.4651 ± 0.0388 |
| wildfire | 0.9563 ± 0.0000 | 0.7128 ± 0.0000 | 0.6745 ± 0.0121 | 0.6838 ± 0.0132 |
| storm | 0.4235 ± 0.0000 | 0.4235 ± 0.0000 | 0.0379 ± 0.0506 | 0.0379 ± 0.0506 |
| landslide | no test pairs | no test pairs | no test pairs | no test pairs |
| volcano | no test pairs | no test pairs | no test pairs | no test pairs |

The spectral rule scores very high on "all" because the weak labels were produced by the same kind of rule. That number mostly measures self-agreement, not disaster detection. The **expert-only columns** are the more meaningful comparison.

**Pixel classifiers.** Logistic regression and a random forest were trained on 200,000 valid pixels from the same bounded pool. Each pixel had 18 features: six pre bands, six post bands and their differences. On the same 102 expert test pairs:

| Model | Expert IoU |
|---|---:|
| Logistic regression | 0.4633 ± 0.0000 |
| Random forest | 0.5283 ± 0.0012 |
| Siamese U-Net | 0.4728 ± 0.0123 |

The U-Net beats logistic regression but not the random forest under this bounded training. Its storm IoU (0.0198, on ten test pairs) is below the best trivial baseline for storm (0.0430).

**Hazard classification.** A small CNN on six-channel post-minus-pre inputs, trained for five epochs on the bounded pool, reaches test **accuracy 0.6240 ± 0.0565** and **macro-F1 0.4636 ± 0.0394** (three seeds). Pairs with no change count as class `no_change`. Macro-F1 averages only the four classes present in test (flood, wildfire, storm, no_change). Volcano and landslide performance is unmeasured.

The companion notebook runs a short, small demonstration and does **not** reproduce these numbers.

## Limitations

The verification finished with 58 checks passed, 9 warnings and 0 failures. The warnings and other known caveats are listed here so you can decide how to use the data.

- **Coverage and imbalance.**
  - The snapshot has 3,850 pairs, below the original 4,000 target, and it is dominated by wildfire and flood.
  - All 15 volcano pairs are in training. The test split has 339 wildfire, 229 flood and 10 storm pairs, and no volcano or landslide pairs.
  - The classification task names six classes, but only four appear in test.
  - Sampling was limited by available events, mapped areas and cloud-free imagery. No samples were invented to fill the gaps.
- **Weak-label circularity and expert/date alignment.**
  - 60.8% of pairs have spectral weak labels, so scores on them partly measure how well a model reproduces the rule.
  - CEMS covers 39.2%, slightly below the 40% target. CEMS polygons may be drawn from other sensors or dates (355 date-mismatch pairs).
  - 14 pairs are flagged suspect. Review flagged pairs before using them as clean evaluation labels.
- **Severity is auxiliary.** The severity masks are a weak dNBR-derived target inside the binary change area, not surveyed burn severity. Spectral change alone does not establish cause, damage level or recovery.
- **Radiometry and stripe-like flags.**
  - 64 date/chip red-band medians fell outside a coarse sanity range.
  - 0.7% of clear-land reflectance medians fell outside 0.02–0.4.
  - Ten spectral bands looked stripe-like. No band was constant, and no saturated pixels were found.
  - These are review heuristics, not confirmed corruption. Water and uniform surfaces can legitimately fall outside land-oriented ranges.
- **Duplicate mask encodings.** 76 files share exact hashes with another file: 38 binary masks and 38 severity masks. A binary mask and its severity mask can legitimately be byte-identical, for example when nothing changed. This does not indicate repeated imagery or leakage.
- **Country boundaries.** For 406 pairs (10.5%), the chip centre falls in a different country from the event's recorded country on a coarse world outline. Cross-border areas, coasts and coarse boundaries explain many of these. Treat country as event metadata, not a verified jurisdiction for each pixel.
- **Residual spatial and temporal correlation.**
  - Nine evaluation pairs lie within 10 km of training pairs.
  - 21 test events share a country and month with training events.
  - Search areas (`event_aois.geojson`) are where imagery was looked for, not damage extents.
- **Bounded benchmark.**
  - The benchmark model used only 192 training pairs and up to ten CPU epochs, and performs poorly on storm.
  - Variation across three seeds does not measure uncertainty over new events or regions.
  - Full-training runtime on Kaggle hardware has not been measured.
- **Starter demonstration.** A two-epoch, 64-pixel quick demonstration in the original starter notebook produced zero IoU for flood, storm and wildfire. Its label handling was checked; the run is simply too small to learn anything. It is useful only as a smoke test, and the benchmark above comes from the separate full-resolution run.
- **Resolution and confounders.**
  - At 10 m, most individual building damage is invisible.
  - Clouds, shadows, snow, seasonal change, terrain, older burn scars and gaps between label and image dates can all look like disaster change.
  - This is an event-selected research snapshot, not a complete disaster inventory or an operational damage assessment.

## Sources, licence and citation

Contains modified Copernicus Sentinel data 2026. Some pre-event images date from late 2025, and those rows carry the corresponding 2025 Sentinel attribution. The builder queries Earth Search on AWS first and Microsoft Planetary Computer as a fallback; every retained scene in this snapshot was read from Planetary Computer.

CEMS-labelled pairs use public observed-event polygons from the Copernicus Emergency Management Service (© 2026 European Union). Every expert row names its activation, area and product in the `attribution` column. Event facts and identifiers come from CEMS, GDACS and NASA EONET. Third-party reports, map layouts and source imagery from those services are not redistributed. The world outline derives from public-domain Natural Earth data. Full terms and links are in `LICENSES.md`.

The original compilation, derived labels, documentation and builder code are released under **CC BY 4.0**. The underlying Copernicus data remain under their own free, full and open terms, and no ownership of the source imagery is claimed. When you reuse pairs, keep the per-row attribution. Nothing here implies endorsement by Copernicus, the European Union, GDACS or NASA, or suitability for operational disaster response.

To cite, use the title, author, year and Kaggle version: *Sentinel-2 Disaster Change 2026* (Gourab Roy, 2026, Kaggle; give the version number you used). Include the Copernicus Sentinel and CEMS credits above.

This is a one-time snapshot of 2026 events and is not scheduled for updates.
