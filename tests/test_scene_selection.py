from src import config
import json,uuid
import numpy as np
from shapely.geometry import box,mapping
from rasterio.transform import from_origin
from src import stac_search,chips
def test_search_preserves_nonmatching_tiles_for_reprojection(monkeypatch):
    event={'event_id':'UNIT_SCENE','event_start':'2026-03-01','event_end':None,'hazard':'flood',
        'aoi_geometry':box(0,0,.01,.01).wkt,'cems_products':'[]','source_ids':'[]','excluded_reason':''}
    work=config.ROOT/'work'/'tmp'/('unit_scene_'+uuid.uuid4().hex)
    def search(aoi,start,end,provider):
        names=['A','C'] if end.isoformat()[:10]<'2026-03-01' else ['B','C']
        return [{'id':n,'properties':{'s2:mgrs_tile':n}} for n in names]
    monkeypatch.setattr(stac_search,'search',search)
    monkeypatch.setattr(stac_search,'provider_health',lambda:{'earth_search_large_ranges_unreliable':False})
    jobs=stac_search.event_search(event,work)
    assert {stac_search.tile(i) for i in jobs[0]['pre']}=={'A','C'}
    assert {stac_search.tile(i) for i in jobs[0]['post']}=={'B','C'}
def test_cloudy_matching_tile_falls_back_to_other_tile(monkeypatch):
    items=[{'id':name,'properties':{'s2:mgrs_tile':name,'datetime':'2026-03-03T10:00:00Z'},
            'geometry':mapping(box(0,0,.02,.02))} for name in ['A','B']]
    def read(item,*args,**kwargs):return np.full((256,256),9 if item['id']=='A' else 4,dtype='uint16')
    monkeypatch.setattr(chips,'read_band',read)
    result=chips.best_scene(items,(0,0,.01,.01),4326,from_origin(0,.01,.01/256,.01/256),'2026-03-01',config.ROOT/'work',preferred='A')
    assert result[2]['id']=='B' and result[0]==1.
