"""Verified documentation, restricted to the audited metadata snapshot."""
import hashlib

SNAPSHOT = {
    'chips.parquet': 'e2bba35abfd32784c87e579a507ecb00a0665da69ea0d14c4765d23464c60367',
    'events.parquet': '0d6c9a223c8410e40a3212c577f9b165984aad4fe2b77a50f3daf2dc9f54dfa0',
}

LIMITATIONS = '''## Remaining limitations of this snapshot

Independent verification of this snapshot completed with 58 PASS, 9 WARN and 0 FAIL. The following limits remain relevant when selecting training data, interpreting scores or designing a new evaluation.

- **Coverage and imbalance.** The 3,850 pairs are below the original 4,000-pair target. There are 2,260 wildfire, 1,505 flood, 70 storm and 15 volcano pairs; no landslide pairs were retained. All 15 volcano pairs are in training. The test split has 339 wildfire, 229 flood and 10 storm pairs, with no volcano or landslide samples. The six-name classification schema does not imply six represented test classes: only flood, wildfire, storm and no_change are represented. Performance on volcano, landslide or a complete calendar year is unmeasured. Available source events, mapped AOIs and valid imagery constrained sampling; quality filters and event/country caps were retained rather than fabricating samples.
- **Label provenance and circular evaluation.** CEMS supplies 1,509 pairs (39.2%, below the 40% target); 2,341 pairs (60.8%) use spectral weak labels. CEMS polygons may come from a different sensor or date and are not pixel-perfect Sentinel-2 truth. Scores against weak masks partly measure reproduction of their generating rule. Report expert-only results alongside mixed-label results; their cohorts differ. There are 355 date-mismatch flags and 14 suspect flags, including seven chips with both flags. The display category shows suspect for seven chips because date_mismatch takes precedence. Retained low-agreement samples require review before use as clean evaluation labels.
- **Auxiliary severity.** Severity is a weak dNBR-derived target on binary change support, not independently surveyed burn severity. Severity 0 combines low dNBR within change support and valid pixels outside it. Binary 255 remains ignored. Spectral change alone cannot establish cause, damage severity or recovery.
- **Radiometry and image-review flags (R05/R06).** Verification found 64 date/chip red-band medians outside a coarse offset-corrected DN interval and 0.7% of clear-land reflectance medians outside 0.02–0.4. Ten spectral bands were flagged as stripe-like; none was constant or identical across every spectral band, and no saturated pixels were detected by that check. These are review heuristics, not confirmed corruption. Dark water and homogeneous surfaces can legitimately fall outside land-oriented bounds. Builder sanity thresholds used raw DN; they do not establish universal physical reflectance bounds. Apply each scene's stored scale/offset before interpreting indices and inspect flagged imagery for the intended use.
- **Duplicate masks (I06).** Seventy-six files occur in exact-hash groups: 38 binary masks and 38 severity masks. A binary mask and its severity mask can legitimately have identical encodings, including unchanged targets. Equal mask hashes do not establish repeated imagery or split leakage; inspect image provenance separately when deduplicating a new benchmark.
- **Country and boundary uncertainty (G04).** Chip centroids disagree with the coarse world-outline country assignment for 406 pairs (10.5%). Countries describe event-centroid metadata; cross-border AOIs, coasts and coarse boundaries can produce disagreement. These cases are unresolved geographic review flags, not 406 confirmed country errors. Do not treat event country as a verified per-pixel jurisdiction. Search AOIs are not damage extents, and topology-valid exports do not certify every source boundary's geographic accuracy.
- **Residual geographic and temporal correlation (S03/S04).** Events are disjoint between splits and no positive-area train/evaluation footprint overlap was found. Nevertheless, nine validation/test chips (0.8%) lie within 10 km of training chips, and 21 test events (23.1%) share a country/month with training events. Event-wise splitting does not guarantee independent landscapes or seasons. Use stronger spatial/temporal grouping for that claim. The 344 South America holdout pairs (8.9%) span the ordinary splits; a domain-shift fit and its validation must both exclude geo_holdout=true.
- **Bounded benchmark and model weaknesses (E04B/E07).** The main model uses 192 of 2,695 training pairs, at most 64 of 577 validation pairs and up to ten CPU epochs. Results are baseline measurements, not full-dataset training or a claim of model superiority. Expert-only Siamese IoU is 0.4728 versus random forest 0.5283 on the identical 102 expert test pairs. Storm IoU is 0.0198 versus the best trivial floor 0.0430, on only ten test pairs. Classification macro-F1 averages the four represented classes; absent-class generalization is unknown. Variation across three model seeds does not measure uncertainty over new events, countries or label errors. Learning-curve fractions refer to the bounded 192-pair pool. High per-chip loss is a review signal, not proof of a bad annotation.
- **Starter demonstration (N03).** The unchanged starter's QUICK setting uses two epochs and 64-pixel inputs and produced zero segmentation IoU for flood, storm and wildfire. Positive-class and ignore handling were checked. This small demonstration is useful for execution checks; the verified benchmark below comes from a separate model run with full-resolution inputs, positive-weighted loss and validation-selected thresholds. Full-training runtime on Kaggle hardware has not been measured.

Ten-metre imagery and resampled 20 m bands limit small-feature detail. Clouds, shadows, snow, seasonal change, terrain, old scars and label/image date gaps can resemble disaster change. This is a one-time event-selected research snapshot, not an exhaustive disaster inventory or an operational damage assessment. Preserve source attribution and distinguish observed labels from weak spectral targets when reusing results.
'''

BENCHMARK = '''## Verified benchmark

These are results from the independent verification of the released snapshot, executed twice from fresh kernels. The final complete verification took 35.6 minutes locally on CPU; both complete runs totaled 79.4 minutes. These times include data checks and all experiments, and are not Kaggle training-time estimates.

**Protocol.** E4 uses a shared-encoder Siamese U-Net with B02, B03, B04, B08, B11 and B12 at full 256 × 256 resolution. Training is bounded to 192 pairs, stratified by hazard, label source and positive status, with up to 64 validation pairs. It uses train-only normalization, Dice plus positive-weighted BCE, ignore value 255, AdamW (learning rate 0.002, weight decay 0.0001), batch size four and up to ten epochs. Checkpoint and threshold selection use validation IoU only (thresholds 0.1–0.9); early stopping has patience four after at least five epochs. Seeds are 42, 43 and 44.

Evaluation covers all 578 test pairs: 102 CEMS expert-labelled and 476 weak-labelled. Expert counts are flood 22, wildfire 70 and storm 10; all-label counts are flood 229, wildfire 339 and storm 10. IoU and F1 pool valid pixel confusion counts within each cohort before averaging model seeds. Values below are mean ± sample standard deviation across three seeds. The spectral rule is deterministic, so its reported standard deviation is zero. It uses the hazard-appropriate rule: dNBR for wildfire and MNDWI change for flood and the represented storm cases. All and expert-only columns are distinct evaluation cohorts, not separately trained models.

### Test IoU

| Hazard | Spectral all | Spectral expert | Siamese all | Siamese expert |
|---|---:|---:|---:|---:|
|all|0.9068 ± 0.0000|0.5296 ± 0.0000|0.4840 ± 0.0103|0.4728 ± 0.0123|
|flood|0.8524 ± 0.0000|0.4164 ± 0.0000|0.2782 ± 0.0153|0.3036 ± 0.0334|
|wildfire|0.9162 ± 0.0000|0.5538 ± 0.0000|0.5090 ± 0.0138|0.5196 ± 0.0153|
|storm|0.2687 ± 0.0000|0.2687 ± 0.0000|0.0198 ± 0.0267|0.0198 ± 0.0267|
|landslide|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|
|volcano|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|

### Test F1

| Hazard | Spectral all F1 | Spectral expert F1 | Siamese all F1 | Siamese expert F1 |
|---|---:|---:|---:|---:|
|all|0.9511 ± 0.0000|0.6925 ± 0.0000|0.6523 ± 0.0094|0.6420 ± 0.0113|
|flood|0.9203 ± 0.0000|0.5879 ± 0.0000|0.4351 ± 0.0189|0.4651 ± 0.0388|
|wildfire|0.9563 ± 0.0000|0.7128 ± 0.0000|0.6745 ± 0.0121|0.6838 ± 0.0132|
|storm|0.4235 ± 0.0000|0.4235 ± 0.0000|0.0379 ± 0.0506|0.0379 ± 0.0506|
|landslide|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|
|volcano|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|N/A (no test chips)|

### Learned comparisons and classification

E3 samples 200,000 valid training pixels from the bounded training pool, using six pre bands, six post bands and six differences (18 features). Both pixel classifiers are evaluated on every test pair with seeds 42/43/44. On the same 102 expert test pairs, logistic-regression IoU is 0.4633 ± 0.0000 and random-forest IoU is 0.5283 ± 0.0012. The Siamese model exceeds logistic regression but trails random forest and the storm trivial floor; no general superiority is claimed.

E7 uses a small CNN on six-channel post-minus-pre inputs, trained for five epochs on the bounded training pool with three seeds. Test accuracy is **0.6240 ± 0.0565** and macro-F1 is **0.4636 ± 0.0394** over the four represented classes. Volcano and landslide are unmeasured in test. Mixed-label spectral scores mainly reflect weak-rule agreement and should not be read as independent disaster-detection accuracy.

The distributed source archive contains the builder, pinned requirements and the snapshot-specific documentation. Detailed experiment records, training cohorts and the executed verification notebook are retained in the publisher's local verification reports; those reports are not included in this dataset package.
'''


def sections(out):
    """Avoid attaching measured full-snapshot claims to quick or changed data."""
    for name, expected in SNAPSHOT.items():
        path = out / name
        if not path.is_file():
            return None
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                return None
    return {'limitations': LIMITATIONS, 'benchmark': BENCHMARK}
