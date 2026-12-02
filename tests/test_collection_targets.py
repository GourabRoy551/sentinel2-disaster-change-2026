import pandas as pd
from src.chips import weak_collection_targets_met,prioritize_extensions,sampled_frame

def test_weak_collection_requires_volume_hazards_geography_and_unique_windows():
    events=pd.DataFrame({'event_id':[f'event_{i}' for i in range(150)],'country_iso3':[f'C{i%25:02}' for i in range(150)]})
    rows=[dict(event_id=f'event_{i%150}',chip_id=f'chip_{i}',label_source='spectral_weak',is_positive=True,hazard='flood' if i<1000 else 'wildfire',epsg=32631,bounds_left=i*2560,bounds_top=2560) for i in range(4000)]
    assert weak_collection_targets_met(rows,events)
    missing_flood=[dict(row,hazard='wildfire') if i==0 else row for i,row in enumerate(rows)]
    assert not weak_collection_targets_met(missing_flood,events)
    assert not weak_collection_targets_met(rows,events.assign(country_iso3='UNK'))
    duplicated=rows[:-1]+[rows[0].copy()]
    assert not weak_collection_targets_met(duplicated,events)

def test_extension_priority_changes_when_hazard_target_is_met():
    events=pd.DataFrame({'event_id':['active'],'country_iso3':['USA']})
    flood=(1,{'event_id':'flood_event','hazard':'flood','country_iso3':'USA'})
    fire=(30,{'event_id':'fire_event','hazard':'wildfire','country_iso3':'USA'})
    rows=[{'event_id':'active','hazard':'flood'} for _ in range(999)]+[{'event_id':'active','hazard':'wildfire'} for _ in range(1000)]
    assert prioritize_extensions([fire,flood],rows,events)[0]==flood
    rows.append({'event_id':'active','hazard':'flood'})
    assert prioritize_extensions([fire,flood],rows,events)[0]==fire

def test_deduplication_recalculates_negative_quota():
    rows=[dict(event_id='expert',chip_id='expert_0',label_source='cems',is_positive=True,epsg=32631,bounds_left=0,bounds_top=2560)]
    rows += [dict(event_id='weak',chip_id=f'weak_{i}',label_source='spectral_weak',is_positive=i<8,epsg=32631,bounds_left=i*2560,bounds_top=2560) for i in range(12)]
    result=sampled_frame(rows);weak=result[result.event_id.eq('weak')]
    assert len(result)==11
    assert weak.is_positive.sum()==7 and (~weak.is_positive).sum()==3
    assert 'expert_0' in set(result.chip_id) and 'weak_0' not in set(result.chip_id)
