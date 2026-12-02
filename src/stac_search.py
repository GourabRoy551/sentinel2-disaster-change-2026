"""Cached public STAC queries with schema-driven band discovery."""
import json,hashlib
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import time
from shapely import wkt,geometry
from .config import ROOT,BAND_MAP,BANDS,WINDOWS,SCENE_CANDIDATE_POLICY,MAX_INVALID_FRAC,MAX_POS_PER_EVENT,decision
from .http import request,atomic,session
PROVIDERS=[('earth_search','https://earth-search.aws.element84.com/v1','sentinel-2-c1-l2a'),
 ('planetary_computer','https://planetarycomputer.microsoft.com/api/stac/v1','sentinel-2-l2a')]
def provider_health():
    path=ROOT/'cache'/'provider_health.json'
    if path.exists():return json.loads(path.read_text())
    # A short body deadline catches endpoints that return headers but stall on COG blocks.
    info={'earth_search_large_ranges_unreliable':False}
    try:
        item=request(PROVIDERS[0][1]+'/search',params={'collections':PROVIDERS[0][2],
            'bbox':'-8,39,-7,40','datetime':'2026-07-01T00:00:00Z/2026-07-10T23:59:59Z','limit':1})['features'][0]
        href=item['assets'][band_assets(item)['B04']]['href'];size=item['assets'][band_assets(item)['B04']].get('file:size',10000000)
        offset=int(size)//3;started=time.time();received=0
        with session().get(href,headers={'Range':f'bytes={offset}-{offset+1048575}'},stream=True,timeout=(10,5)) as response:
            if response.status_code!=206:raise RuntimeError('COG server does not honor ranges')
            for block in response.iter_content(65536):
                received+=len(block)
                if time.time()-started>15:raise TimeoutError('COG range body exceeded deadline')
        if received!=1048576:raise RuntimeError('Incomplete COG range')
        info['probe_bytes']=received
    except Exception as e:
        info['earth_search_large_ranges_unreliable']=True;info['reason']=type(e).__name__
        decision('AWS COG body probe failed ('+type(e).__name__+'); use the public Planetary Computer fallback. Scene provider and actual scale/offset are recorded per scene.')
    atomic(path,json.dumps(info).encode());return info
def band_assets(item):
    mapped={}
    for band in BANDS:
        for key,asset in item['assets'].items():
            eo=asset.get('eo:bands',[])
            if key in BAND_MAP[band] or any(b.get('name')==band for b in eo):mapped[band]=key;break
    if set(mapped)!=set(BANDS):raise ValueError('Missing bands: '+str(set(BANDS)-set(mapped)))
    return mapped
def epsg(item):
    p=item['properties'];value=p.get('proj:epsg')
    if value:return int(value)
    code=p.get('proj:code') or item['assets'][band_assets(item)['B04']].get('proj:code')
    if code:return int(code.split(':')[-1])
    raise ValueError('No projected CRS')
def tile(item):
    p=item['properties']
    return p.get('s2:mgrs_tile') or p.get('grid:code') or str(p.get('mgrs:utm_zone',''))+p.get('mgrs:latitude_band','')+p.get('mgrs:grid_square','')
def offsets(item):
    asset=item['assets'][band_assets(item)['B04']];meta=asset.get('raster:bands',[{}])[0]
    scale=float(meta.get('scale',.0001));offset=meta.get('offset')
    if offset is None:offset=-.1 if float(item['properties'].get('s2:processing_baseline','0'))>=4 else 0.
    return scale,float(offset),float(offset)/scale
def search(aoi,start,end,provider):
    name,url,collection=provider
    params={'collections':collection,'bbox':','.join(map(str,aoi.bounds)),
        'datetime':start.strftime('%Y-%m-%dT00:00:00Z')+'/'+end.strftime('%Y-%m-%dT23:59:59Z'),'limit':100}
    data=request(url+'/search',params=params);features=[]
    for page in range(20):
        features.extend(data.get('features',[]))
        link=next((x for x in data.get('links',[]) if x['rel']=='next'),None)
        if not link:break
        data=request(link['href'],method=link.get('method','GET'),body=link.get('body'))
    clean=[]
    for item in features:
        if item['properties'].get('eo:cloud_cover',100)>=70:continue
        try:band_assets(item);epsg(item)
        except ValueError:continue
        item['_provider']=name;clean.append(item)
    # Keep every valid acquisition; chip scoring chooses clarity, then nearest date.
    clean.sort(key=lambda i:(i['properties'].get('eo:cloud_cover',100),abs((pd.Timestamp(i['properties']['datetime']).tz_localize(None)-end).total_seconds())))
    return clean
def event_search(event,work):
    path=work/'scene_candidates'/f"{event['event_id']}.json"
    signature=event_fingerprint(event);stamp=path.with_suffix('.fingerprint')
    if path.exists() and stamp.exists() and stamp.read_text()==signature:return json.loads(path.read_text())
    if event['excluded_reason']:return []
    start=pd.Timestamp(event['event_start']);window=WINDOWS[event['hazard']]
    labels=json.loads(event['cems_products']);aois=labels or [{'extent':event['aoi_geometry'],'aoi':0,'post_date':None}]
    jobs=[]
    for aoi in aois:
        shape=wkt.loads(aoi['extent']);pre_start=start+timedelta(days=window[0]);pre_end=start+timedelta(days=window[1])
        post_start=start+timedelta(days=window[2]);post_end=start+timedelta(days=window[3])
        if event['hazard']=='wildfire' and event.get('event_end'):
            out=pd.Timestamp(event['event_end']);post_start=max(post_start,out);post_end=max(post_end,out+timedelta(days=40))
        if aoi.get('post_date') and event['hazard']=='flood':
            mapped=pd.Timestamp(aoi['post_date']);post_start=max(start,mapped-timedelta(days=3));post_end=mapped+timedelta(days=3)
        providers=PROVIDERS[::-1] if provider_health().get('earth_search_large_ranges_unreliable') else PROVIDERS
        for provider in providers:
            try:pre=search(shape,pre_start,pre_end,provider);post=search(shape,post_start,post_end,provider)
            except Exception as e:
                decision(event['event_id']+' '+provider[0]+' scene search failed: '+type(e).__name__);continue
            if pre and post:
                jobs.append({'aoi':aoi,'pre':pre,'post':post});break
    atomic(path,json.dumps(jobs).encode());atomic(stamp,signature.encode());return jobs
def event_fingerprint(event):
    health=ROOT/'cache'/'provider_health.json'
    settings={'policy':SCENE_CANDIDATE_POLICY,'windows':WINDOWS,'invalid_fraction':MAX_INVALID_FRAC,'positive_cap':MAX_POS_PER_EVENT}
    return hashlib.sha256(json.dumps([event.get(k) for k in ('event_start','event_end','hazard','aoi_geometry','source_ids','cems_products')]+[health.read_text() if health.exists() else 'unprobed',settings],sort_keys=True,default=str).encode()).hexdigest()
def build(events,work):
    if (work/'scenes_DONE').exists():return pd.read_parquet(work/'scenes.parquet')
    provider_health()
    def run(e):
        try:return e['event_id'],event_search(e,work)
        except Exception as ex:
            decision(e['event_id']+' has no scene search result: '+type(ex).__name__);return e['event_id'],[]
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(run,events.to_dict('records')))
    rows=[]
    for event_id,jobs in results:
        for job in jobs:
            for role in ('pre','post'):
                for item in job[role]:
                    p=item['properties'];scale,offset,boa=offsets(item)
                    rows.append(dict(scene_id=item['id'],event_id=event_id,role=role,datetime=p['datetime'],
                        platform=p.get('platform',''),mgrs_tile=tile(item),epsg=epsg(item),cloud_cover_scene=p.get('eo:cloud_cover'),
                        provider=item['_provider'],stac_href=next((l['href'] for l in item.get('links',[]) if l['rel']=='self'),''),
                        reflectance_scale=scale,reflectance_offset=offset,boa_offset=boa))
    result=pd.DataFrame(rows).drop_duplicates(['scene_id','event_id','role'])
    result.to_parquet(work/'scenes.parquet',index=False);atomic(work/'scenes_DONE',b'complete\n');return result
