"""Artifact-based acceptance tests, including the quick and available full build."""
from src import config
import json,re,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
import nbformat
from jsonschema import validate
from src.qa import check_one
@pytest.fixture(scope='session',params=['upload_quick','upload'])
def dataset(request):
    out=config.ROOT/request.param
    if not (out/'chips.parquet').exists():
        if request.param=='upload':pytest.skip('Full build follows passing quick acceptance tests')
        pytest.fail('Run build_dataset.py --quick before tests')
    return out
def tables(out):return pd.read_parquet(out/'chips.parquet'),pd.read_parquet(out/'events.parquet')
def test_files_and_no_orphans(dataset):
    chips,_=tables(dataset);assert len(chips)>0;assert chips.chip_id.is_unique
    for column in ('pre_path','post_path','mask_path','preview_path'):
        expected=set(chips[column]);assert all((dataset/p).is_file() for p in expected)
        folder=(dataset/next(iter(expected))).parent
        assert {p.relative_to(dataset).as_posix() for p in folder.rglob('*') if p.is_file()}==expected
    expected=set(chips.severity_path.dropna())-{''}
    assert {p.relative_to(dataset).as_posix() for p in (dataset/'masks_severity').rglob('*.tif')}==expected
def test_image_contract(dataset):
    chips,_=tables(dataset)
    for row in chips.sample(min(200,len(chips)),random_state=42).to_dict('records'):check_one(row,dataset)
def test_no_event_leakage_and_ratios(dataset):
    chips,_=tables(dataset)
    assert chips.groupby('event_id').split.nunique().max()==1
    shares=chips.split.value_counts()/len(chips)
    for name,target in [('train',.7),('val',.15),('test',.15)]:assert abs(shares.get(name,0)-target)<=.05,(name,shares.to_dict())
def test_dates_and_window(dataset):
    chips,events=tables(dataset);assert events.event_start.between('2026-01-01','2026-11-30').all()
    assert len(events)<=config.MAX_EVENTS
    joined=chips.merge(events[['event_id','event_start']],on='event_id',validate='many_to_one')
    assert (joined.pre_date<joined.event_start).all();assert (joined.post_date>=joined.event_start).all()
    ends=events.event_end.notna();assert events.loc[ends,'event_end'].between(config.EVENT_START,config.EVENT_END).all()
    censored=events.event_end_censored
    assert pd.api.types.is_bool_dtype(censored)
    assert events.loc[censored,'event_end'].eq(config.EVENT_END).all()
    assert events.loc[censored,'source_event_end'].gt(config.EVENT_END).all()
    assert events.loc[~censored&ends,'event_end'].eq(events.loc[~censored&ends,'source_event_end']).all()

def test_geometry_exports_valid_and_full_precision(dataset):
    events=gpd.read_parquet(dataset/'events.parquet');geo=gpd.read_file(dataset/'event_aois.geojson')
    assert events.geometry.is_valid.all() and geo.geometry.is_valid.all()
    assert geo.crs.to_epsg()==4326 and list(geo.event_id)==list(events.event_id)
    assert all(a.equals_exact(b,1e-12) for a,b in zip(events.geometry,geo.geometry))
    world=gpd.read_file(dataset/'world_outline.geojson');assert world.geometry.is_valid.all() and world.crs.to_epsg()==4326

def test_independent_quality_flags_and_category_precedence(dataset):
    chips,_=tables(dataset);gap=chips.label_date_gap_days.fillna(0).gt(5)
    means=chips.groupby('event_id').baseline_iou_vs_label.mean();suspect=chips.event_id.isin(means[means<.05].index)
    assert pd.api.types.is_bool_dtype(chips.is_suspect) and pd.api.types.is_bool_dtype(chips.is_date_mismatch)
    assert chips.is_date_mismatch.eq(gap).all() and chips.label_quality.eq('date_mismatch').eq(gap).all()
    assert chips.is_suspect.eq(suspect).all() and chips.label_quality.eq('suspect').eq(suspect&~gap).all()

def test_all_severity_files_respect_binary_support(dataset):
    import rasterio
    chips,_=tables(dataset)
    for row in chips[chips.hazard.eq('wildfire')].itertuples():
        with rasterio.open(dataset/row.mask_path) as m,rasterio.open(dataset/row.severity_path) as s:mask=m.read(1);severity=s.read(1)
        assert (severity[mask==0]==0).all() and (severity[mask==255]==255).all()
        assert (mask[severity==3]==1).all()
def test_metadata_complete(dataset):
    metadata=json.loads((dataset/'dataset-metadata.json').read_text(encoding='utf-8'))
    validate(metadata,{'type':'object','required':['title','subtitle','id','licenses','keywords','description','resources'],
        'properties':{'title':{'type':'string','minLength':1,'maxLength':50},'subtitle':{'type':'string','minLength':20,'maxLength':80},
        'id':{'type':'string','pattern':'^[a-z0-9-]+/[a-z0-9-]+$'},'keywords':{'type':'array','minItems':5},
        'licenses':{'type':'array','minItems':1},'resources':{'type':'array','minItems':1}}})
    resources={r['path']:r for r in metadata['resources']}
    assert len(resources)==len(metadata['resources'])
    assert all((dataset/path).is_file() for path in resources)
    for path in dataset.iterdir():
        if path.suffix not in ('.csv','.parquet','.geojson'):continue
        if path.suffix=='.csv':frame=pd.read_csv(path)
        elif path.suffix=='.parquet':frame=pd.read_parquet(path)
        else:frame=gpd.read_file(path)
        fields=resources[path.name]['schema']['fields'];assert {f['name'] for f in fields}==set(frame.columns)
        assert all(f['description'] and f['type'] in ('integer','number','numeric','boolean','string') for f in fields)
    assert all(r['description'] for r in resources.values())
def privacy_check(blob,label):
    # Fragments keep the scanner's own source out of its prohibited-text matches.
    patterns=[rb'[A-Za-z0-9._%+-]{2,64}@[A-Za-z0-9.-]{2,100}\.[A-Za-z]{2,20}',
        b'C:'+bytes([92])+b'Users',b'C:'+bytes([92,92])+b'Users',
        b'to'+b'ken',b'api'+b'key',b'pass'+b'word']
    lower=blob.lower()
    for pattern in patterns:
        if pattern.startswith(b'['):
            # Scan from the rare literal @ rather than retrying the variable-length
            # local part at every binary byte. Existence is equivalent: any local
            # part of length 2..64 has the same final two permitted characters.
            for match in re.finditer(rb'@[A-Za-z0-9.-]{2,100}\.[A-Za-z]{2,20}',blob):
                assert re.fullmatch(rb'[A-Za-z0-9._%+-]{2}',blob[max(0,match.start()-2):match.start()]) is None,label
        elif len(pattern)>5:assert pattern.lower() not in lower,(label,pattern)
        else:
            for match in re.finditer(re.escape(pattern.lower()),lower):
                before=lower[max(0,match.start()-1):match.start()]
                after=lower[match.end():match.end()+1]
                assert (before.isalnum() or before==b'_') or (after.isalnum() or after==b'_'),(label,pattern)
def test_privacy(dataset):
    owner=json.loads((dataset/'dataset-metadata.json').read_text(encoding='utf-8'))['id'].split('/')[0].encode()
    for path in dataset.rglob('*'):
        if not path.is_file():continue
        if path.suffix=='.zip':
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    assert not any(part in name for part in ('cache/','raw/','work/','.venv/','logs/'))
                    payload=archive.read(name);privacy_check(payload,name)
                    if owner!=b'dataset-owner':assert owner.lower() not in payload.lower(),name
        else:privacy_check(path.read_bytes(),path.name)
    for path in [config.ROOT/'starter_notebook.ipynb',config.ROOT/'notebooks'/'starter_notebook.ipynb']:
        if path.exists():privacy_check(path.read_bytes(),path.name)
def test_size_budget(dataset):
    assert sum(p.stat().st_size for p in dataset.rglob('*') if p.is_file())<=config.MAX_TOTAL_GB*1e9

def test_source_archive_matches_current_rebuild(dataset):
    with zipfile.ZipFile(dataset/'source.zip') as archive:
        for name in archive.namelist():
            path=config.ROOT/name
            assert path.is_file() and archive.read(name)==path.read_bytes(),name
def test_readme_real_numbers(dataset):
    text=(dataset/'README.md').read_text(encoding='utf-8')
    assert not re.search(r'\b(?:TBD|XX|TODO)\b',text)
    assert 'execution pending' not in text
    chips,events=tables(dataset);assert f'{len(chips):,}' in text
def test_notebook_executed_end_to_end(dataset):
    work=config.ROOT/('work_quick' if dataset.name=='upload_quick' else 'work')
    assert (work/'notebook_DONE').exists()
    notebook=nbformat.read(work/'starter_notebook_executed.ipynb',as_version=4)
    code=[c for c in notebook.cells if c.cell_type=='code'];assert code
    assert all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    metrics=json.loads((work/'notebook_metrics.json').read_text());assert metrics['quick'] is True
    assert metrics['runtime_seconds']<600 and metrics['n_test']>0
def test_targets_met_or_explained(dataset):
    report=config.ROOT/'reports'/('build_summary_quick.md' if dataset.name=='upload_quick' else 'build_summary.md')
    assert report.exists();text=report.read_text(encoding='utf-8')
    assert 'All volume targets met' in text or 'Shortfalls:' in text
def test_unique_windows_and_geo_holdout(dataset):
    chips,events=tables(dataset)
    assert not chips.duplicated(['epsg','bounds_left','bounds_top']).any()
    assert chips.groupby('event_id').geo_holdout.nunique().max()==1
    held=chips[chips.geo_holdout].event_id.unique();continent=events[events.event_id.isin(held)].continent.unique()
    assert len(continent)==1
def test_label_sampling_and_attribution(dataset):
    chips,_=tables(dataset)
    assert ((chips.change_frac>=.01)|(chips.change_frac==0)).all()
    assert (chips.pre_clear_frac>=.8).all() and (chips.post_clear_frac>=.8).all()
    assert chips.attribution.str.contains(config.ATTRIBUTION,regex=False).all()
    expert=chips[chips.label_source=='cems'];assert expert.cems_product_id.notna().all()
    assert expert.label_image_date.notna().all()
    for _,group in chips.groupby('event_id'):
        positives=int(group.is_positive.sum());negatives=int((~group.is_positive).sum())
        assert positives<=config.MAX_POS_PER_EVENT and negatives<=max(3,int(positives*.5))
