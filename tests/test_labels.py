from src import config
import numpy as np
from src.labels import spectral
def test_indices_use_metadata_offset():
    pre=np.full((11,256,256),2000,dtype='uint16');post=pre.copy()
    pre[3]=5000;pre[9]=2000;post[3]=2000;post[9]=5000
    prediction,severity=spectral(pre,post,'wildfire')
    assert prediction.all() and (severity==3).all()
def test_stable_water_is_not_flood_change():
    pre=np.full((11,256,256),2000,dtype='uint16');pre[1]=5000;post=pre.copy()
    prediction,_=spectral(pre,post,'flood');assert not prediction.any()
def test_cache_fingerprint_tracks_event_identity():
    from src.stac_search import event_fingerprint
    event={'event_start':'2026-03-01','hazard':'flood','source_ids':'["EMSR_A"]','aoi_geometry':'POLYGON EMPTY','cems_products':'[]'}
    assert event_fingerprint(event)==event_fingerprint(dict(event))
    assert event_fingerprint(event)!=event_fingerprint(dict(event,source_ids='["EMSR_B"]'))
    assert event_fingerprint(event)!=event_fingerprint(dict(event,event_start='2026-04-01'))
def test_observed_polygon_collection_matches_union_mask():
    from shapely.geometry import box,GeometryCollection
    from shapely.ops import unary_union
    from rasterio.transform import from_origin
    from src.labels import mask_for
    pre=np.full((11,256,256),2000,dtype='uint16');pre[10]=4;post=pre.copy()
    polygons=[box(10,10,1200,1200),box(1000,1000,2000,2000)]
    args=(pre,post,'flood',from_origin(0,2560,10,10),box(0,0,2560,2560))
    collection,_,_=mask_for(*args,GeometryCollection(polygons))
    merged,_,_=mask_for(*args,unary_union(polygons))
    assert np.array_equal(collection,merged)
def test_invalid_event_coordinates_are_rejected():
    from shapely.geometry import Point
    from src.events_merge import valid_point
    assert valid_point(Point(-105,35))
    assert not valid_point(Point(14,200))
    assert not valid_point(Point(189,7))
    assert not valid_point(Point())
def test_spatial_index_keeps_exact_observed_mask_and_empty_negatives():
    from shapely.geometry import box,GeometryCollection
    from rasterio.transform import from_origin
    from src.labels import mask_for,spatial_parts,nearby_observed
    observed=GeometryCollection([box(100,100,800,800),box(700,700,1400,1400),box(9000,9000,10000,10000)])
    parts,tree=spatial_parts(observed);footprint=box(0,0,2560,2560)
    pre=np.full((11,256,256),2000,dtype='uint16');pre[10]=4;post=pre.copy();post[1]=5000
    args=(pre,post,'flood',from_origin(0,2560,10,10),footprint)
    full,_,_=mask_for(*args,observed)
    local,_,_=mask_for(*args,nearby_observed(parts,tree,footprint))
    assert np.array_equal(full,local)
    empty=nearby_observed(parts,tree,box(20000,20000,22560,22560))
    negative,_,_=mask_for(*args,empty)
    assert not (negative==1).any()
