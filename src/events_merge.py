"""Source-prioritised catalog with spatial/date deduplication."""
import json,math
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import geopandas as gpd
import pycountry
from shapely import wkt,geometry,ops,make_valid
from pyproj import CRS,Transformer,Geod
from . import events_cems,events_gdacs,events_eonet
from .config import ROOT,MAX_EVENTS,EVENT_START,EVENT_END,decision
from .http import download,atomic
GEOD=Geod(ellps='WGS84')
def valid_point(point):
    return bool(point is not None and not point.is_empty and math.isfinite(point.x) and math.isfinite(point.y) and -180<=point.x<=180 and -90<=point.y<=90)
def buffer_m(point,radius=5000):
    if not valid_point(point):raise ValueError('Invalid WGS84 point')
    local=CRS.from_proj4(f'+proj=aeqd +lat_0={point.y} +lon_0={point.x} +datum=WGS84 +units=m')
    forward=Transformer.from_crs(4326,local,always_xy=True).transform
    reverse=Transformer.from_crs(local,4326,always_xy=True).transform
    return ops.transform(reverse,ops.transform(forward,point).buffer(radius))
def polygons(data):
    if not data:return None
    features=data.get('features',[data]) if isinstance(data,dict) else []
    affected=[f for f in features if f.get('properties',{}).get('Class')=='Poly_Affected']
    if affected:features=affected
    result=[]
    for f in features:
        geom=f.get('geometry',f)
        if geom and geom.get('type') in ('Polygon','MultiPolygon'):
            try:result.append(make_valid(geometry.shape(geom)))
            except Exception:pass
    return ops.unary_union(result) if result else None
def countries():
    path=ROOT/'cache'/'naturalearth_countries.geojson'
    download('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson',path)
    return gpd.read_file(path)
def country_at(point,world,fallback='Unknown'):
    hit=world[world.geometry.covers(point)]
    if len(hit):
        r=hit.iloc[0];code=r.get('ADM0_A3','UNK');return code,r.get('ADMIN',fallback),r.get('CONTINENT','Unknown')
    try:return pycountry.countries.lookup(fallback).alpha_3,fallback,'Unknown'
    except LookupError:return 'UNK',fallback,'Unknown'
def hazard(text):
    t=str(text).lower()
    for needle,value in [('flood','flood'),('wild','wildfire'),('fire','wildfire'),('storm','storm'),('cyclone','storm'),('mass','landslide'),('landslide','landslide'),('volcan','volcano'),('earthquake','earthquake')]:
        if needle in t:return value
    return None
def build(work,quick=False):
    work.mkdir(parents=True,exist_ok=True)
    if (work/'events_DONE').exists():return gpd.read_parquet(work/'events.parquet')
    snapshot=ROOT/'cache'/'catalog_sources.json'
    if snapshot.exists():
        cached=json.loads(snapshot.read_text());cems=cached['cems'];gdacs=cached['gdacs'];eonet=cached['eonet']
    else:
        cems=events_cems.fetch();print('CEMS catalog:',len(cems),flush=True)
        gdacs=events_gdacs.fetch();print('GDACS catalog:',len(gdacs),flush=True)
        eonet=events_eonet.fetch();print('EONET catalog:',len(eonet),flush=True)
        atomic(snapshot,json.dumps({'cems':cems,'gdacs':gdacs,'eonet':eonet}).encode())
    world=countries()
    source_counts={'cems':len(cems),'gdacs':len(gdacs),'eonet':len(eonet)}
    if quick:
        # Quick is a three-event integration build, not a full vector acquisition.
        available=[]
        for r in cems:
            manifest=ROOT/'raw'/'cems'/r['code']/'labels.json'
            if manifest.exists() and json.loads(manifest.read_text()):available.append(r)
        if len(available)<3:available=cems
        selected=[]
        for kind in ('flood','wildfire'):
            pool=[r for r in available if hazard(r.get('category'))==kind]
            temperate=[r for r in pool if 20<abs(wkt.loads(r['centroid']).y)<60]
            if pool:selected.append((temperate or pool)[0])
        extra=next((r for r in available if r not in selected and hazard(r.get('category'))=='wildfire' and 20<abs(wkt.loads(r['centroid']).y)<60),None)
        if extra:selected.append(extra)
        cems=selected;gdacs=[];eonet=[]
    def get_vectors(record):
        result=events_cems.vectors(record) if hazard(record.get('category')) in ('flood','wildfire','storm','landslide','volcano','earthquake') else []
        print(f"{record['code']}: {len(result)} mapped AOIs",flush=True);return record['code'],result
    with ThreadPoolExecutor(max_workers=4) as pool:mapped=dict(pool.map(get_vectors,cems))
    rows=[]
    for r in cems:
        h=hazard(r.get('category'));start=str(r.get('eventTime',''))[:10]
        if not h or not EVENT_START<=start<=EVENT_END:continue
        point=wkt.loads(r['centroid']);aoi=ops.unary_union([wkt.loads(a['extent']) for a in r.get('aois',[]) if a.get('extent')])
        if aoi.is_empty:aoi=buffer_m(point)
        labels=mapped.get(r['code'],[])
        for label in labels:label.setdefault('activation_code',r['code'])
        if h=='earthquake' and labels:h='landslide'
        code,name,continent=country_at(point,world,','.join(c.get('name',str(c)) if isinstance(c,dict) else c for c in r.get('countries',[])))
        rows.append(dict(hazard=h,subtype=r.get('subCategory',r.get('category','')),event_start=start,event_end=None,
            country_iso3=code,country_name=name,continent=r.get('continent',continent),centroid_lon=point.x,centroid_lat=point.y,
            geometry=aoi,label_source='cems' if labels else 'spectral_weak',sources=['cems'],source_ids=[r['code']],
            alert_level='',excluded_reason='No confirmed observable mapped surface change' if h=='earthquake' else ('No observed polygons for this hazard' if h in ('storm','landslide','volcano') and not labels else ''),
            cems_products=json.dumps(labels),emsr_code=r['code'],activation_time=r.get('activationTime',''),name=r.get('name','')))
    for r in gdacs:
        p=r['properties'];h={'FL':'flood','WF':'wildfire','VO':'volcano'}[p['eventtype']];alert=p.get('alertlevel','').lower()
        aoi=polygons(r.get('affected_geometry'))
        if alert not in ('orange','red') and (h not in ('flood','wildfire') or aoi is None):continue
        point=geometry.shape(r['geometry']).centroid
        if aoi is None:aoi=buffer_m(point)
        code,name,continent=country_at(point,world,p.get('country','Unknown'))
        rows.append(dict(hazard=h,subtype=p['eventtype'],event_start=p['fromdate'][:10],event_end=p.get('todate','')[:10] or None,
            country_iso3=p.get('iso3') or code,country_name=name,continent=continent,centroid_lon=point.x,centroid_lat=point.y,
            geometry=aoi,label_source='spectral_weak',sources=['gdacs'],source_ids=[p['eventtype']+str(p['eventid'])],alert_level=alert,
            excluded_reason='No expert vectors for this hazard' if h=='volcano' else '',cems_products='[]',emsr_code='',activation_time='',name=p.get('name','')))
    for r in eonet:
        p=r['properties'];point=geometry.shape(r['geometry']).centroid if r.get('geometry') else geometry.Point()
        if not valid_point(point):
            rows.append(dict(hazard='wildfire',subtype='wildfire',event_start=p['date'][:10],event_end=(p.get('closed') or '')[:10] or None,
                country_iso3='UNK',country_name='Unknown',continent='Unknown',centroid_lon=float('nan'),centroid_lat=float('nan'),geometry=geometry.GeometryCollection(),
                label_source='spectral_weak',sources=['eonet'],source_ids=[p['id']],alert_level='',excluded_reason='Invalid or missing WGS84 source coordinates',
                cems_products='[]',emsr_code='',activation_time='',name=p.get('title','')))
            decision(p['id']+' excluded: invalid WGS84 coordinates '+str(r.get('geometry',{}).get('coordinates')))
            continue
        code,name,continent=country_at(point,world)
        rows.append(dict(hazard='wildfire',subtype='wildfire',event_start=p['date'][:10],event_end=(p.get('closed') or '')[:10] or None,
            country_iso3=code,country_name=name,continent=continent,centroid_lon=point.x,centroid_lat=point.y,geometry=buffer_m(point),
            label_source='spectral_weak',sources=['eonet'],source_ids=[p['id']],alert_level='',excluded_reason='',cems_products='[]',emsr_code='',activation_time='',name=p.get('title','')))
    # CEMS first; merge only equal hazards within the stipulated space/time thresholds.
    merged=[]
    for r in rows:
        match=None
        for m in merged:
            if abs(r['centroid_lat']-m['centroid_lat'])>0.6:continue
            if r['hazard']!=m['hazard'] or abs((pd.Timestamp(r['event_start'])-pd.Timestamp(m['event_start'])).days)>10:continue
            if GEOD.inv(r['centroid_lon'],r['centroid_lat'],m['centroid_lon'],m['centroid_lat'])[2]<50000:match=m;break
        if match:
            match['sources']=list(dict.fromkeys(match['sources']+r['sources']))
            match['source_ids']=list(dict.fromkeys(match['source_ids']+r['source_ids']))
            if not match.get('event_end') and r.get('event_end'):match['event_end']=r['event_end']
            alert_rank={'red':3,'orange':2,'green':1,'':0}
            if alert_rank.get(r['alert_level'],0)>alert_rank.get(match['alert_level'],0):match['alert_level']=r['alert_level']
            if r['label_source']=='cems':
                labels=json.loads(match['cems_products'])+json.loads(r['cems_products'])
                match['cems_products']=json.dumps(list({l['product_id']:l for l in labels}.values()))
                match['geometry']=ops.unary_union([match['geometry'],r['geometry']])
        else:merged.append(r)
    eligible=[r for r in merged if not r['excluded_reason']];excluded=[r for r in merged if r['excluded_reason']]
    eligible.sort(key=lambda r:(r['label_source']!='cems',{'red':0,'orange':1}.get(r['alert_level'],2),r['event_start']))
    chosen=[];counts={};hazards={}
    selection_limit=max(0,MAX_EVENTS-len(excluded))
    while eligible and len(chosen)<selection_limit:
        # Honor labels first, then balance hazards and countries within the rank tier.
        tier=eligible[0]['label_source'];pool=[r for r in eligible if r['label_source']==tier]
        allowed=[r for r in pool if counts.get(r['country_iso3'],0)<max(1,int(MAX_EVENTS*.15))]
        if not allowed:eligible=[r for r in eligible if r not in pool];continue
        r=min(allowed,key=lambda x:({'red':0,'orange':1,'green':2}.get(x['alert_level'],3),hazards.get(x['hazard'],0)/({'flood':.4,'wildfire':.3}.get(x['hazard'],.1)),counts.get(x['country_iso3'],0),x['event_start']))
        chosen.append(r);eligible.remove(r);counts[r['country_iso3']]=counts.get(r['country_iso3'],0)+1;hazards[r['hazard']]=hazards.get(r['hazard'],0)+1
    if quick:
        picks=[]
        for kind in ('flood','wildfire'):
            available=[r for r in chosen if r['hazard']==kind]
            if available:picks.append(available[0])
        third=next((r for r in chosen if r['label_source']=='cems' and r not in picks),None)
        if third:picks.append(third)
        chosen=picks
    for index,r in enumerate(chosen+excluded):
        r['event_id']=f'EV2026_{index+1:04d}';r['aoi_geometry']=r['geometry'].wkt
        r['sources']=json.dumps(r['sources']);r['source_ids']=json.dumps(r['source_ids'])
    result=gpd.GeoDataFrame(chosen+excluded,geometry='geometry',crs=4326)
    result.to_parquet(work/'events.parquet',index=False)
    text='# Event catalog\n\nSource records before deduplication: '+str(source_counts)+'\n\n'
    for field in ('hazard','sources','country_name'):
        text+=field+'\n'+result.groupby(field).size().to_string()+'\n\n'
    text+='Events by month\n'+result.event_start.str[:7].value_counts().sort_index().to_string()+'\n'
    expanded=result[['event_id','hazard','event_start','sources']].copy()
    expanded['source']=expanded.sources.map(json.loads);expanded=expanded.explode('source');expanded['month']=expanded.event_start.str[:7]
    text+='\nMerged event counts by source, hazard and month\n'+expanded.groupby(['source','hazard','month']).size().to_string()+'\n'
    (ROOT/'reports'/('events_summary_quick.md' if quick else 'events_summary.md')).write_text(text,encoding='utf-8')
    atomic(work/'events_DONE',b'complete\n')
    return result
