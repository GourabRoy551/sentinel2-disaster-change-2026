"""Kaggle resources, table schemas, attribution and clean source archive."""
from . import config
import json,shutil,zipfile,os,re
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from .http import atomic,text_response
def dataset_identifier():
    value=os.getenv('S2E_KAGGLE_ID')
    prompt=config.ROOT/'CODEX_PROMPT.md'
    if not value and prompt.exists():
        match=re.search(r'(?m)^\*\*Kaggle slug[^\n]*?`([^`]+)`',prompt.read_text(encoding='utf-8'))
        if match:value=match.group(1)
    value=value or 'dataset-owner/sentinel2-disaster-change-2026'
    if not re.fullmatch(r'[a-z0-9-]+/[a-z0-9-]+',value):raise ValueError('Invalid dataset identifier')
    return value
def canonical_country(code,name):
    import pycountry
    code=str(code).upper()
    if pycountry.countries.get(alpha_3=code):return code
    aliases={'SUD':'SDN','SDS':'SSD','SAH':'ESH','PSX':'PSE','ROM':'ROU','TMP':'TLS','ZAR':'COD'}
    if code in aliases:return aliases[code]
    try:return pycountry.countries.lookup(str(name)).alpha_3
    except LookupError:return 'UNK'
def canonical_platform(value,scene_id):
    compact=str(value).upper().replace('SENTINEL','S').replace('-','')
    match=re.search(r'S2[ABC]',compact) or re.search(r'S2[ABC]',str(scene_id).upper())
    return match.group(0) if match else compact
LICENSES='''# Source licences and attribution

## Sentinel-2
Contains modified Copernicus Sentinel data 2026.
Pre-event acquisitions may be from late 2025; those rows also carry the corresponding 2025 Sentinel attribution.
The [official Sentinel legal notice](https://cds.climate.copernicus.eu/licences/ec-sentinel) permits reproduction, distribution and adaptation under the Copernicus free, full and open policy. Stored values are resampled digital numbers; they are not surface-reflectance floats.

## CEMS
The [official citation guidelines](https://mapping.emergency.copernicus.eu/about/citation-guidelines/) require identification of the activation and product. Each expert-labelled chip carries its own product identification.
Required product citation template: “Copernicus Emergency Management Service (© activation_year European Union), [Activation ID] Name of the Area of Interest (AOI): Product Type”.
Only public observed-event vector polygons are used. Third-party source satellite imagery, CEMS website content, map layouts and basemap data are not redistributed. See [CEMS terms](https://mapping.emergency.copernicus.eu/terms-and-conditions/).

## Event catalogs
[GDACS terms](https://www.gdacs.org/About/termofuse.aspx) describe the uncertainty of automated impact estimates. The site links the [European Commission reuse policy](https://commission.europa.eu/legal-notice_en), allowing reuse of EU-owned material under CC BY 4.0 unless otherwise stated. Only event facts, identifiers, derived AOIs and links are retained; no reports or third-party impact content are redistributed.
[NASA EONET](https://eonet.gsfc.nasa.gov/docs/v3) supplies event facts and point locations, primarily for visualization and reference, with links to original sources. Buffered event points are search AOIs, not expert disaster boundaries. NASA's [media usage policy](https://www.nasa.gov/nasa-brand-center/images-and-media/) generally permits reuse of NASA content; third-party source reports are not included.

## World outline
The optional offline world outline derives from [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/), public domain. Boundaries imply no endorsement.

## Dataset
CC BY 4.0 applies to the original dataset compilation, derived labels, documentation and builder code. Underlying Copernicus data retain the source conditions above. Preserve per-row attribution when reusing chips. No endorsement or operational disaster-response suitability is implied.
'''
DESCRIPTIONS={
 'name':'Source event title or band identifier, according to the containing table.',
 'subtype':'More specific source hazard category, preserved from the preferred catalog.',
 'country_iso3':'ISO 3166 alpha-3 country code at the event centroid; UNK if unresolved.',
 'country_name':'Country name at the event centroid, with source-name fallback for offshore points.',
 'continent':'Continent from CEMS or Natural Earth; used for domain-shift grouping.',
 'alert_level':'GDACS green, orange or red alert where available; empty if not supplied.',
 'emsr_code':'Preferred Copernicus EMS activation identifier, if present.',
 'activation_time':'UTC time when the CEMS activation was requested, if available.',
 'scene_id':'Provider STAC item identifier of the actual source scene.',
 'pre_scene_id':'STAC identifier of the image used for the pre-event chip.',
 'post_scene_id':'STAC identifier of the image used for the post-event chip.',
 'role':'pre or post relative to the parent event.',
 'datetime':'UTC scene acquisition timestamp in ISO 8601 format.',
 'platform':'Canonical Sentinel-2 spacecraft code S2A, S2B or S2C, derived from STAC.',
 'mgrs_tile':'Scene MGRS tile identifier, as reported by its provider.',
 'cloud_cover_scene':'Scene-level cloud cover percentage from eo:cloud_cover; below 70.',
 'provider':'earth_search or planetary_computer, identifying the actual serving imagery catalog.',
 'stac_href':'Public unsigned URL of the source STAC item.',
 'reflectance_scale':'Multiplicative conversion from scene digital number to BOA reflectance.',
 'reflectance_offset':'Additive BOA reflectance offset; not applied to stored image bands.',
 'days_pre_to_event':'Whole calendar days from pre acquisition to event start, positive.',
 'days_event_to_post':'Whole calendar days from event start to post acquisition, nonnegative.',
 'cems_product_id':'Expert mapped product identifier; empty for spectral weak labels.',
 'label_sensor':'Sensor used by CEMS to draw the observed-event polygons.',
 'band_index':'One-based band position in each image GeoTIFF.',
 'wavelength_um':'Band centre wavelength in micrometres; null for categorical SCL.',
 'native_resolution_m':'Native source pixel size in metres, before resampling to 10 m.',
 'scale_offset_notes':'Channel interpretation, resampling and radiometric conversion notes.',
 'month':'UTC event-start calendar month, YYYY-MM.',
 'events':'Number of catalog events starting in this month and hazard, including exclusions.',
 'chips':'Number of retained chip pairs assigned to this event-start month and hazard.',
 'ADMIN':'Natural Earth country administration name for offline map display.',
 'CONTINENT':'Natural Earth continent name for offline map display.',
 'event_id':'Stable snapshot event identifier; splits are assigned at this level.',
 'chip_id':'Unique event and projected-grid window identifier.',
 'hazard':'Catalog hazard; unchanged negative chips retain their event hazard.',
 'label_source':'cems expert observed-event polygons or spectral_weak index-derived labels.',
 'label_quality':'Display category: date_mismatch takes precedence, then suspect, then expert/weak. Independent flags preserve both conditions.',
 'is_date_mismatch':'True exactly when label_date_gap_days exceeds five days, independently of suspect status.',
 'is_suspect':'True when the final event mean baseline IoU is below 0.05, independently of mapped-image date gaps.',
 'baseline_iou_vs_label':'Spectral baseline intersection over union on valid pixels; circular for weak labels.',
 'split':'Event-disjoint train, val, test; excluded for catalog events without usable chips.',
 'geo_holdout':'True for events in the selected held-out continent; independent domain-shift flag.',
 'aoi_geometry':'AOI polygon in WKT, longitude/latitude EPSG:4326; search boundary, not necessarily change extent.',
 'geometry':'AOI geometry in EPSG:4326 (GeoParquet WKB, GeoJSON geometry).',
 'boa_offset':'Additive digital-number offset; reflectance = (DN + boa_offset) * reflectance_scale.',
 'attribution':'Required source credits for this chip, including CEMS product where used.',
 'change_frac':'Changed pixels divided by all 65536 chip pixels, excluding ignored pixels from numerator.',
 'ignore_frac':'Fraction of all pixels labelled 255 (cloud, nodata, or outside mapped extent).',
 'cems_products':'JSON list of mapped AOIs, observed polygons, product identifiers and source-image dates.',
 'sources':'JSON list of contributing catalog sources, merged within 50 km and 10 days.',
 'source_ids':'JSON list of original source identifiers for traceability.',
 'excluded_reason':'Reason for exclusion or absent imagery; empty when catalog event is eligible.',
 'n_chips':'Number of retained chip pairs belonging to this event.',
 'n_pos_chips':'Number of retained chips with at least one percent changed pixels.',
 'event_start':'UTC event start calendar date, within the requested 2026 window.',
 'event_end':'Source end date censored at the snapshot cutoff where necessary; a censored bound is not a confirmed event cessation date.',
 'source_event_end':'Original uncensored source-reported endpoint, retained for provenance; may be after the snapshot observation cutoff.',
 'event_end_censored':'True when source_event_end exceeds the snapshot cutoff and event_end is the cutoff observation bound.',
 'label_date_gap_days':'Absolute day difference between mapped source image and selected post image; null for weak labels.',
 'is_positive':'True when change_frac is at least 0.01; false for exactly unchanged negatives.',
}
def describe(name):
    if name in DESCRIPTIONS:return DESCRIPTIONS[name]
    if name.endswith('_path'):return 'Relative path to the '+name.replace('_path','').replace('_',' ')+' file; empty if not applicable.'
    if name.startswith('bounds_'):return 'Chip '+name[7:]+' coordinate in the native projected CRS, metres.'
    if name.endswith('_clear_frac'):return 'Fraction of pixels outside invalid SCL classes 0,1,3,8,9,10 for '+name.split('_')[0]+' scene.'
    if name.endswith('offset'):return 'Unapplied additive '+('digital-number' if 'boa' in name else 'reflectance')+' offset for the scene.'
    if name.endswith('scale'):return 'Multiplicative conversion from stored digital number to reflectance.'
    if name in ('lon','centroid_lon'):return 'Longitude of chip or event centroid, degrees east (EPSG:4326).'
    if name in ('lat','centroid_lat'):return 'Latitude of chip or event centroid, degrees north (EPSG:4326).'
    if name=='epsg':return 'Projected coordinate reference system EPSG integer code.'
    if name in ('pre_date','post_date','label_image_date'):return name.replace('_',' ').capitalize()+' in UTC (ISO calendar date).'
    return name.replace('_',' ').capitalize()+'.'
def field_type(series):
    if pd.api.types.is_bool_dtype(series):return 'boolean'
    if pd.api.types.is_integer_dtype(series):return 'integer'
    if pd.api.types.is_numeric_dtype(series):return 'numeric'
    return 'string'
def band_table():
    waves=[.490,.560,.665,.842,.705,.740,.783,.865,1.610,2.190,None]
    return pd.DataFrame([{'band_index':i+1,'name':name,'wavelength_um':waves[i],
        'native_resolution_m':10 if i<4 else 20,'scale_offset_notes':'Categorical SCL, nearest resampling; no reflectance scale.' if name=='SCL' else 'uint16 DN preserved; reflectance = DN * scene scale + scene offset. 20 m bands use bilinear resampling.'} for i,name in enumerate(config.BANDS)])
def readme(events,chips,work,out):
    from .verified_readme import sections
    verified=sections(out)
    active=events[events.event_id.isin(chips.event_id)];size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())/1e9
    counts=chips.hazard.value_counts().to_dict();labels=chips.label_source.value_counts().to_dict();holdout=json.loads((work/'holdout.json').read_text())
    providers=pd.read_parquet(out/'scenes.parquet').provider.value_counts().to_dict()
    metrics_path=work/'notebook_metrics.json';metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    baseline='Notebook execution pending; this package is not yet accepted.'
    if metrics:
        baseline='CPU QUICK benchmark, '+str(metrics['epochs'])+' training epochs; '+str(metrics['n_train'])+' training chips and '+str(metrics['n_test'])+' test chips. Values are pixel-weighted over the evaluated test subset.\n\n|Hazard|Baseline IoU|Baseline F1|Siamese IoU|Siamese F1|\n|---|---:|---:|---:|---:|\n'
        for r in metrics['results']:baseline+=f"|{r['hazard']}|{r['baseline_iou']:.4f}|{r['baseline_f1']:.4f}|{r['model_iou']:.4f}|{r['model_f1']:.4f}|\n"
    benchmark=verified['benchmark'] if verified else '## Starter benchmark\n\n'+baseline+'\n\nThe small shared-encoder Siamese U-Net uses B02, B03, B04, B08, B11 and B12, train-only normalisation, ignored-pixel masking and validation-based checkpoint selection. QUICK reduces the chip subset, spatial size and epochs for CPU execution. These are illustrative small-subset results, not a fully trained leaderboard benchmark. The notebook runs offline; full-mode GPU runtime has not been measured on Kaggle.'
    limitations=verified['limitations'] if verified else ''
    return f'''# Sentinel-2 Disaster Change 2026

{len(active)} events, {len(chips):,} before/after chip pairs, {len(counts)} hazards and {active.country_iso3[active.country_iso3!='UNK'].nunique()} countries. Packaged data occupy approximately {size:.3f} GB. Event starts span {active.event_start.min()} to {active.event_start.max()}, within 2026-01-01 through 2026-11-30. Each pair covers 2.56 × 2.56 km on a 256 × 256 grid at 10 m. Hazard counts: {counts}. Label-source counts: {labels}.

Fresh 2026 events, available expert CEMS polygons, explicit weak-label flags and event-wise splits support three tasks: binary disaster change segmentation; chip-level hazard classification (flood, wildfire, storm, landslide, volcano, or no_change); and pre/post change detection benchmarks using dNBR and MNDWI changes. For classification assign no_change where is_positive is false; the hazard field records the parent event.

## Files and bands

images/pre and images/post contain 11-band uint16 GeoTIFFs; masks contains uint8 change masks; masks_severity contains four-class wildfire severity; previews contains 768 × 256 before / after / overlay strips. events, scenes and chips are CSV and Parquet tables; events.parquet is GeoParquet. event_aois.geojson contains event search AOIs. bands documents image channels; daily_counts contains monthly event/chip counts by hazard. world_outline.geojson is an optional offline Natural Earth outline. source.zip contains the builder, pinned requirements and tests. The publisher's starter notebook is delivered next to upload, not inside the dataset.

|Index|Band|Wavelength µm|Native m|
|---:|---|---:|---:|
'''+''.join(f"|{r['band_index']}|{r['name']}|{r['wavelength_um'] if pd.notna(r['wavelength_um']) else 'categorical'}|{r['native_resolution_m']}|\n" for r in band_table().to_dict('records'))+f'''
All channels are on the same 10 m grid. Twenty-metre spectral bands use bilinear resampling; SCL uses nearest. Raw DN values retain each scene's scale and offset; commonly reflectance = DN × 0.0001 − 0.1 (boa_offset = −1000 DN). Do not compute indices on uncorrected DN. Use per-scene values in scenes and chips.

Mask values: 0 = unchanged, 1 = changed, 255 = ignore (invalid in either date or outside mapped area). Ignore 255 in loss and metrics. Wildfire severity is constrained to binary change support: on binary class 1, use 0 = dNBR <0.1, 1 = 0.1–0.27, 2 = 0.27–0.66, 3 = ≥0.66. On valid binary class 0, severity is 0 regardless of dNBR; on binary 255, severity is 255. Thus high severity is always a subset of binary change. Severity 0 means no spectral burn detected or outside the labelled change support.

```python
import rasterio
with rasterio.open('images/pre/<chip_id>.tif') as src:
    dn = src.read().astype('float32')
reflectance = dn[:10] * 0.0001 - 0.1  # use actual scene metadata
rgb = reflectance[[2, 1, 0]].transpose(1, 2, 0)
```

## Labels and limitations

CEMS observed-event polygons are rasterised at pixel centres, without permanent-water or modelled-event layers. Source product IDs, sensor and image dates accompany chips. Weak wildfire labels use offset-corrected dNBR ≥0.27; weak flood labels require post MNDWI >0 and pre MNDWI ≤0. A 3 × 3 opening and minimum 20-pixel connected component remove small noise. Wildfire severity remains an auxiliary weak spectral target, constrained to the final binary change support for both CEMS and weak-labelled chips; it is not expert severity annotation. Primary binary labels are unchanged by severity processing.

is_date_mismatch is true exactly when the mapped-image/post-scene gap exceeds five days. is_suspect independently marks event mean baseline IoU below 0.05, retaining suspect samples for scrutiny. label_quality gives date_mismatch precedence over suspect, otherwise expert for CEMS and weak for index-derived targets; use the two boolean flags when both conditions matter. label_source always preserves provenance. The spectral baseline matches weak targets by construction, so their high scores do not demonstrate independent accuracy. Evaluate expert-labelled samples separately.

Event endpoints use an observation cutoff of 2026-11-30. source_event_end preserves the original reported endpoint; event_end is capped at that cutoff only when event_end_censored is true. A censored endpoint is an observation bound, not confirmation that the event ended. Search AOIs and world outlines are exported with full floating-point coordinate precision and validated after GeoJSON round-trip; source geometry is preserved in provenance and topology repairs are recorded in the build reports.

Ten-metre resolution cannot resolve most individual building damage. Clouds, shadows, snow, seasonal change, pre-existing scars, terrain and source-date gaps affect labels. Event point buffers are search regions, not damage extents. Earthquakes without confirmed visible mapped surface change are excluded in the event catalog. No samples are fabricated to meet targets. Inspect excluded_reason in events and label_quality in chips for unavailable data and suspect labels.

## Splits

Train/validation/test use a deterministic seed of 42 and disjoint events, targeting 70/15/15 by chip count with hazard stratification. Counts: {chips.split.value_counts().to_dict()}. Repeated projected windows across overlapping events are removed. Nearby but non-identical windows may still be spatially correlated. geo_holdout flags all {holdout['continent']} events ({holdout['chip_fraction']:.1%} of chips) for a separate domain-shift experiment; train only on geo_holdout=false when performing that experiment. This flag is independent of the ordinary split.

{limitations}

{benchmark}

## Collection and sources

Public [CEMS](https://mapping.emergency.copernicus.eu/), [GDACS](https://www.gdacs.org/) and [NASA EONET](https://eonet.gsfc.nasa.gov/) events are merged by hazard, distance under 50 km and dates within ten days. [Earth Search STAC](https://earth-search.aws.element84.com/v1) is the configured public primary, with [Planetary Computer](https://planetarycomputer.microsoft.com/) used when primary access fails. Actual retained scene/event/role associations by provider: {providers}. SCL candidate windows select the clearest pre and post scenes with closest-date ties. Only AOI-intersecting windows are read; pairs fail if either date has more than 20% invalid SCL pixels. Positive chips have at least 1% changed pixels, negatives exactly zero. Masks and files are checked for alignment, radiometry and dates before event-wise splitting.

Contains modified Copernicus Sentinel data 2026. CEMS credits: Copernicus Emergency Management Service (© 2026 European Union), with activation, AOI and product details in each attribution row. Original compilation and derived content: CC BY 4.0; source conditions and official legal links are in LICENSES.md. Cite this dataset by its title, year and version, and preserve the applicable source credits. Update frequency: Never (one-time 2026 snapshot).
'''
def build(events,chips,work,out,quick=False):
    from .privacy import sanitize_rasters
    from .reconcile import catalog,quality_flags,write_geojson,world_outline,POLICY
    if not (work/'reconcile_DONE').exists() or (work/'reconcile_DONE').read_text(encoding='utf-8').strip()!=POLICY:raise RuntimeError('Run the reconcile stage before packaging this snapshot')
    events=catalog(events);chips=quality_flags(chips)
    sanitize_rasters(out)
    scenes=pd.read_parquet(work/'scenes.parquet')
    available_events=set(scenes.event_id)
    attempted_events={path.stem for path in (work/'event_chips').glob('*.json')}
    associations=pd.concat([chips[['event_id','pre_scene_id']].rename(columns={'pre_scene_id':'scene_id'}).assign(role='pre'),
        chips[['event_id','post_scene_id']].rename(columns={'post_scene_id':'scene_id'}).assign(role='post')]).drop_duplicates()
    scenes=scenes.merge(associations,on=['scene_id','event_id','role'],how='inner',validate='one_to_one')
    scenes['platform']=[canonical_platform(value,identifier) for value,identifier in zip(scenes.platform,scenes.scene_id)]
    # Keep catalog exclusions, but explicitly identify eligible events without usable imagery.
    events=events.copy()
    for index,row in events[(events.n_chips==0)&events.excluded_reason.eq('')].iterrows():
        if row.event_id not in available_events:reason='No paired acquisitions in the required date windows'
        elif row.event_id not in attempted_events:reason='Not sampled: global chip or size budget reached'
        else:reason='No retained chip after quality, sampling and deduplication filters'
        events.at[index,'excluded_reason']=reason
    events['country_iso3']=[canonical_country(code,name) for code,name in zip(events.country_iso3,events.country_name)]
    events=events.drop(columns=['cems_products'],errors='ignore')
    resources=[]
    def resource(path,frame,description):
        resources.append({'path':path,'description':description,'schema':{'fields':[
            {'name':str(c),'type':field_type(frame[c]),'description':describe(str(c))} for c in frame.columns]}})
    for name,table in [('events',events),('scenes',scenes),('chips',chips)]:
        table.to_parquet(out/f'{name}.parquet',index=False)
        plain=pd.DataFrame(table.copy())
        if 'geometry' in plain:plain['geometry']=events.geometry.to_wkt(rounding_precision=-1)
        plain.to_csv(out/f'{name}.csv',index=False)
        for suffix in ('csv','parquet'):resource(f'{name}.{suffix}',plain,f'{name.capitalize()} metadata with source provenance and documented fields.')
    bands=band_table();bands.to_csv(out/'bands.csv',index=False);bands.to_parquet(out/'bands.parquet',index=False)
    for suffix in ('csv','parquet'):resource('bands.'+suffix,bands,'Ordered image channels and reflectance interpretation.')
    event_month=events[['event_id','hazard','event_start']].copy();event_month['month']=event_month.event_start.str[:7]
    chip_month=chips.merge(event_month[['event_id','month']],on='event_id')
    daily=event_month.groupby(['month','hazard']).size().rename('events').to_frame().join(chip_month.groupby(['month','hazard']).size().rename('chips'),how='left').fillna(0).reset_index()
    daily['chips']=daily.chips.astype(int);daily.to_csv(out/'daily_counts.csv',index=False);daily.to_parquet(out/'daily_counts.parquet',index=False)
    for suffix in ('csv','parquet'):resource('daily_counts.'+suffix,daily,'Monthly event and chip counts, by hazard; filename follows the project specification.')
    write_geojson(events,out/'event_aois.geojson');resource('event_aois.geojson',pd.DataFrame(events[[c for c in events.columns if c!='geometry']+['geometry']]),'Event AOI polygons in EPSG:4326, full coordinate precision; includes explicit empty geometries for catalog exclusions.')
    world=gpd.read_file(config.ROOT/'cache'/'naturalearth_countries.geojson')[['ADMIN','CONTINENT','geometry']]
    world,repairs=world_outline(world);write_geojson(world,out/'world_outline.geojson');atomic(config.ROOT/'reports/remediation'/('world_geometry_repairs_'+out.name+'.json'),json.dumps(repairs,indent=2).encode());resource('world_outline.geojson',pd.DataFrame(world),'Topology-valid public-domain Natural Earth world outline, full coordinate precision, for offline notebook EDA.')
    for directory,description in [('images/pre','Pre-event 11-band uint16 chips.'),('images/post','Post-event aligned 11-band uint16 chips.'),('masks','Binary change: 0,1,255 ignore.'),('masks_severity','Binary-supported wildfire dNBR severity: 0,1,2,3,255 ignore; valid unchanged pixels are 0.'),('previews','Before / after / overlay JPEG strips.')]:
        representative=next(iter(sorted((out/directory).glob('*'))),None)
        if representative:
            resources.append({'path':representative.relative_to(out).as_posix(),
                'description':f'Folder {directory}/: {description} This file represents the folder; all file paths are indexed in chips.csv.'})
    (out/'LICENSES.md').write_text(LICENSES,encoding='utf-8');(config.ROOT/'LICENSES.md').write_text(LICENSES,encoding='utf-8')
    text=readme(events,chips,work,out);(out/'README.md').write_text(text,encoding='utf-8')
    if not quick:(config.ROOT/'README.md').write_text(text,encoding='utf-8')
    metadata={'title':'Sentinel-2 Disaster Change 2026','subtitle':'Aligned disaster image pairs, masks and event-wise splits for 2026',
        'id':dataset_identifier(),'licenses':[{'name':'CC-BY-4.0'}],
        'keywords':['earth and nature','image','computer vision','environment','natural disasters'],'expectedUpdateFrequency':'never','description':text,'resources':resources}
    atomic(out/'dataset-metadata.json',json.dumps(metadata,indent=2,ensure_ascii=False).encode('utf-8'))
    with zipfile.ZipFile(out/'source.zip.tmp','w',zipfile.ZIP_DEFLATED) as archive:
        files=[config.ROOT/'build_dataset.py',config.ROOT/'requirements.txt',config.ROOT/'requirements-lock.txt',config.ROOT/'pytest.ini',config.ROOT/'HOW_TO_RUN.md']
        files+=list((config.ROOT/'src').glob('*.py'))+list((config.ROOT/'tests').glob('*.py'))
        for path in files:
            if path.exists():archive.write(path,path.relative_to(config.ROOT).as_posix())
    (out/'source.zip.tmp').replace(out/'source.zip');atomic(work/'package_DONE',b'complete\n')
def summary(events,chips,work,out,elapsed):
    if (out/'events.parquet').exists():events=gpd.read_parquet(out/'events.parquet')
    active=events[events.event_id.isin(chips.event_id)];files=[p for p in out.rglob('*') if p.is_file()];size=sum(p.stat().st_size for p in files)/1e9
    targets={'events >=150':len(active)>=150,'chips >=4000':len(chips)>=4000,'CEMS chips >=40%':float(chips.label_source.eq('cems').mean())>=.4,
        'countries >=25':active.country_iso3[active.country_iso3!='UNK'].nunique()>=25,'flood chips >=1000':int(chips.hazard.eq('flood').sum())>=1000,'wildfire chips >=1000':int(chips.hazard.eq('wildfire').sum())>=1000}
    status=json.loads((work/'notebook_metrics.json').read_text())
    return '# Build summary\n\n'+f'Events with chips: {len(active)}; catalog rows: {len(events)}; pairs: {len(chips)}; countries: {active.country_iso3[active.country_iso3!="UNK"].nunique()}.\n\nHazards: {chips.hazard.value_counts().to_dict()}.\n\nLabels: {chips.label_source.value_counts().to_dict()}.\n\nSize: {size:.4f} GB; files: {len(files)}; elapsed build wall time including resumes: {elapsed/3600:.2f} hours.\n\nTargets: {targets}.\n\nNotebook: {status["runtime_seconds"]:.1f} seconds; {status["epochs"]} epochs, {status["n_test"]} evaluated test chips.\n\n'+('All volume targets met.\n' if all(targets.values()) else 'Shortfalls: eligible 2026 source events, mapped AOI coverage, retained cloud/radiometry-valid windows and country/hazard caps constrain the available samples. Per-event chip budgets and all quality thresholds were preserved. Catalog exclusions and candidate failure CSV record the specific unavailable cases. A small quick build deliberately does not meet full volume targets.\n')+'\nSplits by hazard:\n'+pd.crosstab(chips.hazard,chips.split).to_string()+'\n\nFailures: see reports/chip_failures.csv. Decisions: reports/decisions.md. No publishing or Kaggle upload was performed.\n'
