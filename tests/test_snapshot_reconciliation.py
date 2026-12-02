"""Regressions for the four independent audit failures."""
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box,Polygon,GeometryCollection
from rasterio.transform import from_origin
from src import config
from src.reconcile import catalog,quality_flags,write_geojson,world_outline
from src.labels import mask_for

def test_tiny_valid_ring_survives_geojson_roundtrip(tmp_path):
    tiny=[(1.5,1.5),(1.5+1e-14,1.5),(1.5,1.5+1e-14),(1.5,1.5)]
    polygon=Polygon(box(1,1,2,2).exterior.coords,[tiny]);assert polygon.is_valid
    frame=gpd.GeoDataFrame({'event_id':['tiny','excluded'],'geometry':[polygon,GeometryCollection()]},crs=4326)
    path=tmp_path/'events.geojson';write_geojson(frame,path);loaded=gpd.read_file(path)
    assert loaded.geometry.is_valid.all() and loaded.geometry.iloc[1].is_empty
    assert loaded.geometry.iloc[0].equals_exact(polygon,0)
    assert json.loads(path.read_text(encoding='utf-8'))['features'][1]['geometry']['type']=='GeometryCollection'

def test_actual_cached_outline_repairs_are_topology_valid():
    path=config.ROOT/'cache/naturalearth_countries.geojson'
    source=gpd.read_file(path)[['ADMIN','CONTINENT','geometry']];fixed,repairs=world_outline(source)
    assert fixed.geometry.is_valid.all()
    assert {r['country'] for r in repairs}==set(source.loc[~source.geometry.is_valid,'ADMIN'])
    assert all(r['relative_area_change']<=1e-5 for r in repairs)
    assert list(source.ADMIN)==list(fixed.ADMIN)

def test_censored_endpoint_preserves_source_and_is_idempotent():
    frame=gpd.GeoDataFrame({'event_id':['ongoing','known','unknown'],'event_start':['2026-11-29']*3,'event_end':['2026-12-01','2026-11-30',None],'aoi_geometry':['']*3,'geometry':[box(0,0,1,1)]*3},crs=4326)
    fixed=catalog(frame)
    assert fixed.event_end.iloc[:2].tolist()==['2026-11-30','2026-11-30'] and pd.isna(fixed.event_end.iloc[2])
    assert fixed.source_event_end.iloc[:2].tolist()==['2026-12-01','2026-11-30'] and pd.isna(fixed.source_event_end.iloc[2])
    assert fixed.event_end_censored.tolist()==[True,False,False]
    pd.testing.assert_frame_equal(fixed,catalog(fixed))

def test_date_mismatch_and_suspect_remain_independent():
    chips=pd.DataFrame({'event_id':['low','low','good'],'baseline_iou_vs_label':[0.,0.,.5],'label_source':['cems']*3,'label_date_gap_days':[6.,2.,0.],'label_quality':['suspect','suspect','expert']})
    fixed=quality_flags(chips)
    assert fixed.is_suspect.tolist()==[True,True,False]
    assert fixed.is_date_mismatch.tolist()==[True,False,False]
    assert fixed.label_quality.tolist()==['date_mismatch','suspect','expert']
    pd.testing.assert_frame_equal(fixed,quality_flags(fixed))

def burned_pair():
    pre=np.full((11,256,256),2000,dtype='uint16');pre[10]=4;post=pre.copy()
    pre[3]=5000;pre[9]=2000;post[3]=2000;post[9]=5000
    return pre,post

def test_severity_cannot_extend_expert_binary_support():
    pre,post=burned_pair();post[10,0,255]=8
    mask,severity,_=mask_for(pre,post,'wildfire',from_origin(0,2560,10,10),box(0,0,2560,2560),box(1280,0,2560,2560))
    assert (mask[:,:128]==0).all() and (severity[:,:128]==0).all()
    assert (severity[mask==1]==3).all()
    assert severity[0,255]==mask[0,255]==255
    assert np.all(mask[severity==3]==1)

def test_removed_weak_speckle_does_not_leave_high_severity():
    pre=np.full((11,256,256),2000,dtype='uint16');pre[10]=4;post=pre.copy()
    pre[3,100:102,100:102]=5000;post[9,100:102,100:102]=5000
    mask,severity,_=mask_for(pre,post,'wildfire',from_origin(0,2560,10,10),box(0,0,2560,2560))
    assert not mask.any() and not severity.any()
