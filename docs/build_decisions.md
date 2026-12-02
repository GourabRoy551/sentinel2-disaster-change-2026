# Build decisions

- Authorized remediation of the four verification blockers is documented in reports/remediation/decisions.md, with original evidence under reports/remediation/before_rebuild/. Preserve imagery and primary binary masks; rebuild severity support, quality flags, snapshot endpoint provenance and geometry exports. Rerun quick/full tests and read-only verification. No Kaggle publication or upload.
- Remediation completed: quick and full rebuilds succeeded, all 56 tests passed, and both complete fresh-kernel audits returned READY_WITH_WARNINGS (58 PASS, 9 WARN, 0 FAIL). All four blockers are cleared and all 51 verification-artifact checks pass. The 15,400 primary files retain original SHA-256 values; the completed rebuilt upload/ stayed unchanged throughout verification. Final records: reports/remediation/change_log.md and completion_summary.json. No Kaggle publication or upload occurred.
- Subsequently authorized README revision completed: publish the verified benchmark and all remaining limitations in both README copies and the packaged description; preserve the text in the snapshot-guarded build template and synchronize source archives. All eight relevant acceptance checks and 18 documentation checks pass; SHA-256 confirms all 17,673 non-documentation/archive files in upload/ unchanged. Preserve earlier verification evidence rather than rewriting its historical manifests. Current changes, decisions and exact hashes are in reports/readme_update/. No Kaggle publication or upload occurred.

- All project outputs, dependency caches and temporary files are kept under the project root. No publishing is authorized or performed.
- Use Python 3.11, available locally, and pin the resolved environment after installation.
- Use 11 image bands: ten spectral bands plus SCL, matching the explicit GeoTIFF specification and acceptance criteria. The mention of 12 bands is inconsistent with the enumerated bands.
- Preserve the requested 2026 event window. Never substitute historical events, synthetic imagery or invented labels to meet volume targets.
- The Kaggle account identifier explicitly required by the metadata specification is the sole allowed account identifier; omit it elsewhere. Source code reads optional credentials from environment only. Privacy checks match credential assignments and values, rather than harmless source-code references to environment variable names.
- A three-event quick build cannot meet 70/15/15 within five percentage points while keeping events disjoint if all three events contribute similar chip counts. Use positive quick event budgets 21/5/4 (30 pairs) where data permit; full-build ratios remain strict.
- Official CEMS citation guidelines differ from the prompt's expected attribution. Use the actual activation/product citation: Copernicus Emergency Management Service (copyright activation year European Union), activation ID and product identification.

- Inspected real GDACS geometry collections: they contain both Poly_Affected and a broader Poly_Global. Select Poly_Affected when present, rather than unioning unrelated search footprints.

- Public catalogs returned 77 CEMS activations, 8133 GDACS events and 9280 unique EONET wildfire identifiers before cross-source deduplication. Use monthly GDACS pagination and collapse repeated EONET observations by identifier to earliest date.

- Use a bounded candidate search (up to eight scenes per MGRS tile per role), sorted by scene cloud and date, then choose the best chip-level SCL clarity from that candidate set. This bounds remote window work; it is not an exhaustive search of all acquisitions.

- Use CC BY 4.0 for the original compilation and derived content while preserving Sentinel legal notices and CEMS per-product citations. Reuse event facts and derived search AOIs only; do not redistribute source reports, third-party imagery or CEMS basemaps.

- Privacy scanning treats the forbidden five-letter credential keyword as a standalone word, so the legitimate pinned dependency whose name contains that sequence does not trigger a false positive. Emails, user directory paths and longer secret keywords remain forbidden.

- CPU notebook QUICK uses 64-pixel model inputs, at most 64 training chips, two epochs and full-resolution test masks. Larger GPU mode is provided but no unmeasured Kaggle GPU runtime claim is made.

- The quick build acquires vectors for its three selected CEMS integration events only, preferring already-cached temperate flood/wildfire cases. Catalog discovery still covers the full event window; full vector acquisition is deferred to the full build. This avoids making a three-event smoke build download every full-catalog vector package.

- The initial Ecuador quick event failed the 20% SCL invalid threshold in every candidate. Replace it with a cached temperate CEMS wildfire event; preserve all quality thresholds. Subsample the smaller quick events to allow event-disjoint 70/15/15 ratios with at most 30 pairs.

- Avoid reading windows whose mapped AOI coverage is below 60%, since they necessarily fail the 40% ignore ceiling. Skip scenes not intersecting a chip, reuse COG handles, and stop candidate scoring at 100% clear after ordering by date. These improve runtime without relaxing quality checks.

- Fixed a quick-build cache identity bug: changing selected events can reuse numbered event IDs. Scene and chip checkpoints now include a hash of the source IDs, event dates, hazard, AOI and mapped products. Mismatched partial records are discarded; source-window caches remain keyed by scene and actual projected bounds.

- Earth Search is the inspected primary catalog, but its large COG ranges repeatedly stalled/truncated in the live test (238516 of 1588159 bytes). Use the documented public Planetary Computer fallback for imagery. A body-deadline health probe makes this choice automatically in fresh builds. Preserve raw DN, record provider and inferred baseline-dependent BOA offset; never persist public SAS signing responses or signed URLs.

- Labels are rasterised during aligned chip generation so positive/negative sampling can use the actual mask; the labels stage records completion of that work. Weak-label spectral baselines use corrected reflectance; auxiliary severity is weak even on CEMS-labelled wildfire chips.

- The Kaggle metadata schema was checked against the current official CLI documentation: resources list every table column, numeric types use the documented numeric spelling, and expectedUpdateFrequency is never. No Kaggle API authentication or publishing command is invoked.

- Use a compact seven-pair quick fixture with event budgets 5/1/1, giving exact feasible event-disjoint proportions of 71.4/14.3/14.3 percent and six distinct visual examples. This replaces the earlier optional 30-pair budget; the specification sets an upper bound of 30, and the full build retains its original sampling caps.

- No continent has 8–15% of chips in work_quick; choose Europe (100.0%), closest to 11.5%.

- Quick build acceptance: 15 tests passed, with 12 full-build cases skipped because the full dataset does not exist yet. The seven-pair integration fixture spans three events/countries; the CPU notebook completed in 6.9 seconds. Begin the full build only after this passing gate.

- Inspected CEMS layers[].json: these are actual CRS84 GeoJSON FeatureCollections (verified EMSR900 observedEventA), not vector-tile manifests. Prefer these direct observed-event vector downloads; use full product ZIPs only as a fallback. Reuse already parsed shapefiles. This substantially reduces product-bundle I/O without changing mapped labels.

- Cross-source merges retain the known event end and strongest alert level, and combine expert AOIs from merged CEMS activations while preserving each product activation citation. Apply catalog selection in the stated label / alert / hazard balance / country priority order.

- Profiling found full-AOI polygon dissolution consuming minutes per complex CEMS layer. Preserve validated observed polygons in a GeometryCollection and burn their common value onto chip grids. A regression test confirms pixel-exact agreement with a geometric union for overlapping polygons; full-AOI dissolution is unnecessary for the binary target.

- Inspected a slow pending CEMS response: an observed-event GeoJSON is 25,294,481 bytes and supports byte ranges. A 128 KiB range completed in 0.36 seconds. Large public static S3 JSON/product responses now use validated, cached 128 KiB ranges with ETag identity and retries; a restart reuses completed parts. Imagery remains bounded COG window reads from the verified fallback.

- EMSR884 product 2616 unavailable: HTTPError

- EMSR884 product 2607 unavailable: HTTPError

- EMSR884 product 2625 unavailable: HTTPError

- EMSR884 product 2618 unavailable: HTTPError

- EMSR867 product 2445 unavailable: HTTPError

- EMSR884 product 2612 unavailable: HTTPError

- The full catalog crashed on an EONET latitude of 200. Inspected all source points: GDACS has zero invalid points; EONET has three (EONET_20386 [189,7], EONET_20162 [203,3], EONET_20156 [14,200]). Do not swap or guess coordinates. Retain these as excluded catalog rows with empty geometry and a clear reason; reject them before any projection or imagery search.

- EONET_20386 excluded: invalid WGS84 coordinates [189, 7]

- EONET_20162 excluded: invalid WGS84 coordinates [203, 3]

- EONET_20156 excluded: invalid WGS84 coordinates [14, 200]

- EV2026_0045 planetary_computer scene search failed: HTTPError

- EV2026_0035 planetary_computer scene search failed: HTTPError

- EV2026_0042 planetary_computer scene search failed: HTTPError

- EV2026_0040 planetary_computer scene search failed: HTTPError

- EV2026_0046 planetary_computer scene search failed: HTTPError

- EV2026_0035 planetary_computer scene search failed: HTTPError

- EV2026_0042 planetary_computer scene search failed: HTTPError

- EV2026_0040 planetary_computer scene search failed: HTTPError

- EV2026_0077 planetary_computer scene search failed: HTTPError

- EV2026_0089 planetary_computer scene search failed: HTTPError

- EV2026_0096 planetary_computer scene search failed: HTTPError

- EV2026_0070 planetary_computer scene search failed: HTTPError

- EV2026_0182 planetary_computer scene search failed: HTTPError

- EV2026_0155 planetary_computer scene search failed: HTTPError

- EV2026_0181 planetary_computer scene search failed: HTTPError

- EV2026_0179 planetary_computer scene search failed: HTTPError

- EV2026_0277 planetary_computer scene search failed: HTTPError

- EV2026_0276 planetary_computer scene search failed: HTTPError

- EV2026_0279 planetary_computer scene search failed: HTTPError

- EV2026_0265 planetary_computer scene search failed: HTTPError

- EV2026_0280 planetary_computer scene search failed: HTTPError

- EV2026_0282 planetary_computer scene search failed: HTTPError

- EV2026_0281 planetary_computer scene search failed: HTTPError

- The 400-event catalog ceiling includes excluded audit rows. Correct the initial 413-row intermediate catalog by retaining the first 387 ranked eligible events plus all 13 exclusions. Renumber excluded records to match a fresh capped build. Source/API caches and unchanged eligible scene fingerprints remain reusable.

- Replaced four-event batch barriers with a continuously refilled four-process queue after observing two finished workers idle behind larger events. Reserve chip and size capacity for all active jobs. Resume completed event/sample checkpoints. Sort records by label source, event and chip before duplicate removal, making expert-label preference and duplicate resolution deterministic.

- Removed the initial eight-acquisition-per-tile bound to follow the requested chip-level clarity selection across all returned valid acquisitions. All acquisition metadata were already fetched and cached. The event fingerprint now includes this policy and core quality/window settings, invalidating stale scene/sample checkpoints. Replace previous bounded-candidate records with newly scored results; retain immutable source-window caches.

- Keep the required account identifier confined to dataset-metadata.json. Read it from the supplied local prompt or optional S2E_KAGGLE_ID, with a generic standalone-source fallback. Remove the literal account identifier from builder source and assert that it does not appear in source.zip. This resolves the privacy constraint while preserving the explicitly requested current metadata placeholder.

- Profiling two chip workers found full-collection GEOS intersections dominating runtime. Index atomic observed geometries with STRtree, calculate the same positive-area sampling flag from nearby parts, and rasterise only parts whose bounds intersect a chip. A regression test proves identical masks for overlapping and distant polygons, including correctly empty expert-negative windows. This changes neither scene choices nor labels; retain existing sample fingerprints and resume completed chips.

- Window-only transport benchmark on two Azure COG windows: serial 5.55 seconds, default multi-range 3.77 seconds, identical uint16 pixel SHA-256 values. Restore GDAL default multi-range/multiplex reads within the existing four raster-reader processes. Metadata HTTP workers and raster-reader process count remain capped at four; no additional Python HTTP workers are introduced.

- Export spacecraft names as canonical S2A/S2B/S2C codes. Validate country codes against ISO 3166 alpha-3, normalize legacy Natural Earth aliases, and use UNK for unresolved non-ISO regions. This affects metadata formatting only; source geometry, event IDs, scene choices, image pixels and splits are preserved. Re-run the package stage with the latest code before final acceptance.

- Corrected per-chip MGRS fallback: retain all returned pre/post tiles instead of globally discarding noncommon tiles; try another covering post tile when matching-tile candidates are absent or all fail the clear-fraction threshold. Reproject onto the output grid as specified. Two regression tests verify noncommon candidate preservation and cloudy matching-tile fallback. Scene policy v3 invalidates earlier pair selection so the full result follows the corrected coverage rules; source/API/window caches remain reusable.

- Inspected the four NoReadablePostScene candidates in EV2026_0014 against all three AOI job footprints: zero returned post acquisitions overlap those chip windows. These are footprint-coverage exclusions, not evidence of corrupted imagery or failed HTTP transport.

- The byte-level privacy email regex dominated binary-file scan time. Search from the literal @ and validate its preceding two permitted local-part characters; this is equivalent to existence of the original 2..64-character local part. Verified agreement on 5,030 random and boundary cases. Keep the same domain, suffix, path and secret-pattern rules; no files are exempted.

- Preserve the privacy keyword scanner semantics while scanning lowercase bytes once and finding rare literal words before checking ASCII word boundaries. All patterns agree with the original on 5,180 random and boundary cases; the comparison benchmark is in the build console. This avoids costly case-insensitive searches at every compressed binary byte.

- The strict byte scan found two apparent email patterns inside DEFLATE-compressed raster payloads; all raster metadata were clean. Losslessly re-encode only affected TIFFs at another DEFLATE level, preserve uint16/uint8 arrays, full profile, CRS, transform, descriptions, colour interpretation, scale/offset and tags, and verify exact equality before atomic replacement. Record equal before/after pixel hashes in reports/privacy_reencoding.json. Apply this guard in packaging without exempting binary files or weakening acceptance patterns.

- Some AOI jobs have 71?109 pre/post SCL acquisitions before the 20 selected spectral-band handles are added. Increase the per-process open-reader cache from 64 to 256 to avoid evicting and reopening these COGs repeatedly. The same four reader processes, bounded source windows, GDAL byte-cache limits, scene scoring, labels and output pixels are preserved. Resume all completed events and per-chip records without changing their fingerprints.

- Kaggle 2.2.5 validate_resources requires every resources.path to be an actual file and rejects image directory paths. Describe each image folder through a real representative image resource, explicitly naming its folder and chips.csv index in the description. Keep all CSV/Parquet/GeoJSON resources with full column schemas. Validate with the installed SDK resource methods extracted offline, without authentication, API calls or publishing.

- Inspected all 196 NoReadablePostScene failures from EV2026_0028 against every returned post footprint: {'no_returned_post_coverage': 196}. Retain its 41 accepted pairs and keep uncovered candidates in the failure audit.

- The first weak event EV2026_0070 spent minutes intersecting all 149,144 bounding-grid cells with a 337,124-character AOI before selecting at most 480. Use a lazy Fisher?Yates permutation and a prepared AOI, stopping after the same candidate limit. Filtering a uniform permutation preserves uniform sampling without replacement over eligible cells, seed 42, grid alignment and >=60% AOI coverage. Regression tests cover a trillion-cell bounding grid and exact eligibility with holes. Version weak sample checkpoints separately; preserve all valid CEMS checkpoints and window caches. New sampler benchmark: 0.0229 seconds for 480 candidates.

- After all 69 CEMS events completed, 1,485 expert pairs were retained before global deduplication. Early weak events were downloading up to 20 full-band negatives before learning how many were permitted, then discarding most. Process weak candidates for positives with the same four-band index prefilter, then reuse cached candidate windows to read full bands only for the final allowed negatives. Preserve the same grid, seed, candidate pool, label algorithm, clear/radiometry thresholds and caps. Accepted samples resume unchanged. An offline end-to-end regression verifies an unchanged event keeps three negatives, reads remaining full bands only for those three, and resumes without additional reads. Quick/current suite: 23 passed, 12 full-artifact checks pending.

- Use staged weak sampling: first inspect a uniform prefix of 40 eligible cells per AOI across the complete ranked catalog, then extend nonexhausted AOIs to 160 and 480 candidates, prioritising events that already yielded positives. Extend only while the requested >=4,000 unique pairs, >=150 events, >=25 countries, and >=1,000 flood and wildfire pairs are unmet. Preserve all accepted samples, expert labels, maximum 40 positives/event, final negative quotas, date/cloud/radiometry rules, four workers, and global file/size caps. Mark fully exhausted small grids so they are not rescanned. The CEMS fraction is audited separately because adding weak labels cannot improve it. Regression tests verify sample preservation, increasing positive/negative counts, exhaustion, cached resume, and target checks after deduplication. Current suite: 25 passed, 12 full-artifact checks pending.

- When extending weak candidates, prioritise a hazard still below 1,000 pairs, then missing countries/events if their coverage targets are unmet, then positive yield. This prevents a productive, already sufficient hazard from consuming the global size/chip budget before the other requested hazard is represented.

- Offline expert-capacity audit examined 103 AOIs from CEMS events below the 60-pair event budget. None has more than 480 eligible geometric-positive grid cells, so the positive candidate-pool ceiling did not truncate those AOIs. Doubling that pool exposes no new geometric-positive windows. Only EV2026_0028 has a truncated geometric-negative pool (231 cells versus 120 sampled), with eight negative slots remaining. Across all expert events, even filling every one of the 93 currently unfilled negative quota slots would raise 1,485 pairs only to 1,578, below the 1,600 needed for 40% of 4,000. Preserve the existing mapped-date, cloud and radiometry criteria; explain any expert-share shortfall using reports/expert_capacity_audit.json rather than changing label provenance.

- After flood coverage exceeded 1,000 pairs, the first extension pass was still using its initial hazard priority. Recompute the remaining queue priority whenever a worker becomes available. Also detect chip records newer than an event checkpoint, so a resumed smaller pass consolidates valid samples committed during an interrupted larger pass. Regression tests reproduce the older-checkpoint/newer-sample situation and verify the completed samples are retained without extra reads. Final sampling now recalculates negative quotas after expert-first window deduplication; collection targets use that same final selection. Remove unindexed unfinished files only inside the five output-image folders, and deduplicate failure audit rows. Current suite: 27 passed, 12 full-artifact checks pending.

- Observed the 160-candidate pass spending most subsequent time on zero-positive flood AOIs after flood coverage already exceeded 1,000 pairs. Keep the completed 160-candidate checkpoints, but let remaining productive events extend directly to the existing maximum of 480 candidates instead of waiting for every low-yield AOI to finish an intermediate pass. All 387 eligible events already received the 40-candidate initial pass. The final candidate cap, uniform sampling, accepted samples and quality rules are unchanged; collection still stops only when the requested volume/geographic/hazard targets are met or configured candidate/capacity limits are exhausted.



- Final audit isolated three rejected windows with apparent footprint coverage. Two EV2026_0035 windows failed in an earlier AOI and were skipped when later overlapping AOIs had clear post scenes. Mark only accepted windows as seen, preserve existing accepted expert samples, version completed expert attempt policy, and retry rejected windows in later AOIs. The EV2026_0253 post SCL COG lacks its CRS tag although STAC declares EPSG:32634 with an exactly matching 5490x5490 shape and 20 m affine. Recover only the CRS from authoritative STAC after verifying grid metadata; reject inconsistent grids. Add regression tests for both cases and reprocess the affected event while retaining window caches. Select the cover from moderately changed expert-labelled chips across distinct events, avoiding uninformative full-water weak examples. Eighteen focused unit tests pass.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 SCL: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B03: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B11: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B02: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B04: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B08: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B05: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B06: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B07: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B8A: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- S2C_MSIL2A_20260408T094031_R036_T34TCQ_20260408T132108 B12: GeoTIFF CRS tag absent; use STAC CRS 32634 after verifying exact source shape and matching affine transform.

- Final verified delivery supersedes intermediate counts: 317 retained events, 3,850 pairs, 134 known ISO country/territory codes; 1,509 CEMS and 2,341 weak pairs. All 42 tests pass with no skips, the source archive matches current files, and installed Kaggle resource validation passes offline. Preserve the configured quality/candidate limits and document the 150-pair and 0.8052-percentage-point expert-share shortfalls in reports/build_summary.md. No publishing or Kaggle upload was performed.

- No continent has 8–15% of chips in work_quick; choose Europe (100.0%), closest to 11.5%.
