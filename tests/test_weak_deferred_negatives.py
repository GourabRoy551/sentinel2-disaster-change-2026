import json
import os
from collections import Counter
import numpy as np
from shapely.geometry import box
from shapely.ops import transform
from pyproj import Transformer
from src import chips

def weak_fixture(tmp_path,monkeypatch):
    work=tmp_path/'work';out=tmp_path/'out'
    (work/'scene_candidates').mkdir(parents=True)
    for folder in ('images/pre','images/post','masks','masks_severity','previews'):(out/folder).mkdir(parents=True)
    cells=[(0.,1900+index//5,190+index%5,box((190+index%5)*2560,(1900+index//5)*2560,(191+index%5)*2560,(1901+index//5)*2560)) for index in range(20)]
    extent=box(190*2560-100,1900*2560-100,195*2560+100,1904*2560+100)
    geographic=transform(Transformer.from_crs(32631,4326,always_xy=True).transform,extent)
    before={'id':'before','properties':{'datetime':'2026-02-25T10:00:00Z'}}
    after={'id':'after','properties':{'datetime':'2026-03-05T10:00:00Z'}}
    job={'pre':[before],'post':[after],'aoi':{'extent':geographic.wkt}}
    (work/'scene_candidates'/'EV_TEST.json').write_text(json.dumps([job]))
    event={'event_id':'EV_TEST','label_source':'spectral_weak','hazard':'flood','event_start':'2026-03-01','sources':'["gdacs"]'}
    monkeypatch.setattr(chips,'event_fingerprint',lambda event:'fixture')
    monkeypatch.setattr(chips,'epsg',lambda item:32631)
    monkeypatch.setattr(chips,'tile',lambda item:'31TXX')
    monkeypatch.setattr(chips,'offsets',lambda item:(.0001,-.1,-1000))
    monkeypatch.setattr(chips,'weak_candidate_cells',lambda extent,limit:cells[:limit])
    scl=np.full((256,256),4,dtype='uint16')
    monkeypatch.setattr(chips,'best_scene',lambda items,*args,**kwargs:(1.,0,items[0],scl))
    reads=Counter()
    def read(item,band,*args):
        reads[band]+=1
        return np.full((256,256),1000,dtype='uint16')
    monkeypatch.setattr(chips,'read_band',read)
    return work,out,event,reads

def test_unchanged_event_reads_full_bands_only_for_retained_negatives(tmp_path,monkeypatch):
    work,out,event,reads=weak_fixture(tmp_path,monkeypatch)
    result=chips.event_chips(event,str(work),str(out),60)
    assert len(result['rows'])==3
    assert not any(row['is_positive'] for row in result['rows'])
    assert not result['failures']
    for band in set(chips.config.BANDS)-{'B03','B11','SCL'}:assert reads[band]==6
    saved=reads.copy()
    assert chips.event_chips(event,str(work),str(out),60)==result
    assert reads==saved
    incomplete=out/'images'/'pre'/'uncommitted.tif';incomplete.write_bytes(b'unfinished')
    import pandas as pd
    chips.remove_unindexed_files(pd.DataFrame(result['rows']),out)
    assert not incomplete.exists()
    assert all((out/row['pre_path']).exists() for row in result['rows'])

def test_candidate_extension_preserves_samples_and_detects_exhaustion(tmp_path,monkeypatch):
    work,out,event,reads=weak_fixture(tmp_path,monkeypatch)
    def read(item,band,bounds,*args):
        reads[band]+=1
        changed=int(bounds[0]//2560)%5>=3
        value=5000 if item['id']=='after' and band=='B03' and changed else 1000
        return np.full((256,256),value,dtype='uint16')
    monkeypatch.setattr(chips,'read_band',read)
    first=chips.event_chips(event,str(work),str(out),60,5)
    checkpoint=work/'event_chips'/'EV_TEST.json'
    first_content=checkpoint.read_text();first_stat=checkpoint.stat()
    assert sum(row['is_positive'] for row in first['rows'])==2
    extended=chips.event_chips(event,str(work),str(out),60,20)
    assert {row['chip_id'] for row in first['rows']}<={row['chip_id'] for row in extended['rows']}
    assert sum(row['is_positive'] for row in extended['rows'])==8
    assert sum(not row['is_positive'] for row in extended['rows'])==4
    reads_before=reads.copy()
    assert chips.event_chips(event,str(work),str(out),60,20)==extended
    assert reads==reads_before
    # Restore the older event checkpoint while retaining the committed samples,
    # reproducing a crash before an expanded event checkpoint was saved.
    checkpoint.write_text(first_content)
    os.utime(checkpoint,ns=(first_stat.st_atime_ns,first_stat.st_mtime_ns))
    recovered=chips.event_chips(event,str(work),str(out),60,5)
    assert {row['chip_id'] for row in recovered['rows']}=={row['chip_id'] for row in extended['rows']}
    assert reads==reads_before
    exhausted=chips.event_chips(event,str(work),str(out),60,40)
    assert exhausted['candidate_exhausted']
    reads_before=reads.copy()
    assert chips.event_chips(event,str(work),str(out),60,480)==exhausted
    assert reads==reads_before

def test_failed_expert_window_can_retry_in_later_overlapping_aoi(tmp_path,monkeypatch):
    work,out,event,reads=weak_fixture(tmp_path,monkeypatch)
    event.update(label_source='cems',sources='["cems"]',emsr_code='EMSR_FIXTURE')
    path=work/'scene_candidates'/'EV_TEST.json';first=json.loads(path.read_text())[0]
    first['aoi'].update(geometry=first['aoi']['extent'],aoi=1,product_id='first',product_type='DEL',post_date='2026-03-05')
    second=json.loads(json.dumps(first));second['aoi'].update(aoi=2,product_id='second')
    first['post'][0]['id']='uncovered'
    path.write_text(json.dumps([first,second]))
    scl=np.full((256,256),4,dtype='uint16')
    monkeypatch.setattr(chips,'best_scene',lambda items,*args,**kwargs:None if items[0]['id']=='uncovered' else (1.,0,items[0],scl))
    result=chips.event_chips(event,str(work),str(out),1)
    assert len(result['rows'])==1 and result['rows'][0]['cems_product_id']=='second'
