"""Versioned, offline normalization of existing snapshot outputs and fresh builds."""
from . import config
import json,hashlib,shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely import geometry,make_valid,ops
from .http import atomic
from .labels import index,constrain_severity
POLICY='snapshot_and_binary_severity_v1'

def quality_flags(chips):
    result=chips.copy();means=result.groupby('event_id').baseline_iou_vs_label.mean()
    result['is_suspect']=result.event_id.isin(means[means<.05].index)
    result['is_date_mismatch']=result.label_date_gap_days.fillna(0).gt(5)
    result['label_quality']=np.where(result.is_date_mismatch,'date_mismatch',np.where(result.is_suspect,'suspect',np.where(result.label_source.eq('cems'),'expert','weak')))
    return result

def catalog(events):
    result=events.copy()
    if 'source_event_end' not in result:result['source_event_end']=result.event_end
    result['event_end_censored']=False
    for idx,row in result.iterrows():
        source=row.source_event_end
        if pd.isna(source) or source=='':end=None
        else:
            source=str(source);end=min(source,config.EVENT_END)
            if end<row.event_start:raise ValueError('Source endpoint precedes event start: '+row.event_id)
            result.at[idx,'event_end_censored']=source>config.EVENT_END
        result.at[idx,'event_end']=end
        if row.geometry is None or not row.geometry.is_valid:raise ValueError('Invalid native event AOI: '+row.event_id)
    result['aoi_geometry']=result.geometry.to_wkt(rounding_precision=-1)
    return result

def polygonal(geom):
    if geom.geom_type=='Polygon':return geom
    if geom.geom_type=='MultiPolygon':return geom
    parts=[]
    for part in getattr(geom,'geoms',[]):
        p=polygonal(part)
        if not p.is_empty:parts.append(p)
    return ops.unary_union(parts) if parts else geometry.GeometryCollection()

def world_outline(frame):
    result=frame.copy();changes=[]
    for idx,row in result.iterrows():
        old=row.geometry
        if old is None:raise ValueError('Missing world outline')
        if old.is_valid:continue
        new=polygonal(make_valid(old))
        if new.is_empty or not new.is_valid:raise ValueError('World outline repair failed')
        drift=abs(new.area-old.area)/max(old.area,1e-20)
        if drift>1e-5:raise ValueError('World outline repair changes area materially')
        result.at[idx,'geometry']=new
        changes.append({'country':row.get('ADMIN',''),'area_before_degrees2':old.area,'area_after_degrees2':new.area,'relative_area_change':drift,'hausdorff_distance_degrees':old.hausdorff_distance(new)})
    return result,changes

def write_geojson(frame,path):
    """Use round-trippable double precision, avoiding collapsed tiny native rings."""
    if frame.crs.to_epsg()!=4326 or frame.geometry.isna().any() or not frame.geometry.is_valid.all():raise ValueError('Invalid source GeoJSON geometry/CRS')
    features=[]
    for row in frame.to_dict('records'):
        geom=row.pop('geometry');props={}
        for key,value in row.items():
            if isinstance(value,np.generic):value=value.item()
            if value is pd.NA or value is None or isinstance(value,float) and np.isnan(value):value=None
            props[key]=value
        features.append({'type':'Feature','properties':props,'geometry':geometry.mapping(geom)})
    data={'type':'FeatureCollection','name':path.stem,'crs':{'type':'name','properties':{'name':'urn:ogc:def:crs:OGC:1.3:CRS84'}},'features':features}
    temporary=path.with_name(path.name+'.validated.tmp')
    atomic(temporary,json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8'))
    check=gpd.read_file(temporary)
    if len(check)!=len(frame) or not check.geometry.is_valid.all() or check.crs.to_epsg()!=4326:raise ValueError('GeoJSON round-trip validity failure')
    if not all(a.equals_exact(b,1e-12) for a,b in zip(frame.geometry,check.geometry)):raise ValueError('GeoJSON coordinate precision changed')
    temporary.replace(path)

def _severity_job(job):
    row,out,backup=job;out=Path(out);path=out/row['severity_path'];original=Path(backup)/out.name/row['severity_path']
    with rasterio.open(out/row['pre_path']) as src:p=src.read((4,10)).astype('float32')*row['pre_scale']+row['pre_offset']
    with rasterio.open(out/row['post_path']) as src:q=src.read((4,10)).astype('float32')*row['post_scale']+row['post_offset']
    with rasterio.open(out/row['mask_path']) as src:mask=src.read(1)
    delta=index(p[0],p[1])-index(q[0],q[1]);expected=constrain_severity(np.digitize(delta,[.1,.27,.66]).astype('uint8'),mask)
    with rasterio.open(path) as src:
        old=src.read(1);profile=src.profile.copy();tags=src.tags();band_tags=src.tags(1);descriptions=src.descriptions;colors=src.colorinterp;scales=src.scales;offsets=src.offsets
    if original.exists():
        with rasterio.open(original) as src:before=src.read(1)
    else:before=old
    changed=int((before!=expected).sum());current_change=int((old!=expected).sum())
    if current_change:
        original.parent.mkdir(parents=True,exist_ok=True)
        if not original.exists():shutil.copy2(path,original)
        temporary=path.with_name(path.name+'.reconcile.tmp')
        with rasterio.open(temporary,'w',**profile,predictor=1,zlevel=6) as dst:
            dst.write(expected,1);dst.update_tags(**tags);dst.update_tags(1,**band_tags);dst.descriptions=descriptions;dst.colorinterp=colors;dst.scales=scales;dst.offsets=offsets
        with rasterio.open(temporary) as src:
            assert np.array_equal(src.read(1),expected) and src.profile==profile
            assert src.descriptions==descriptions and src.tags()==tags and src.tags(1)==band_tags
        temporary.replace(path)
    return {'chip_id':row['chip_id'],'severity_path':row['severity_path'],'changed_pixels':changed,'written_this_pass':bool(current_change),'before_pixel_sha256':hashlib.sha256(before.tobytes()).hexdigest(),'after_pixel_sha256':hashlib.sha256(expected.tobytes()).hexdigest(),'high_outside_binary_before':int(((before==3)&(mask==0)).sum()),'high_outside_binary_after':int(((expected==3)&(mask!=1)).sum())}

def build(events,chips,work,out):
    before_quality=chips.label_quality.copy();events=catalog(events);chips=quality_flags(chips)
    backup=config.ROOT/'reports/remediation/before_rebuild/severity';backup.mkdir(parents=True,exist_ok=True)
    jobs=[(row,str(out),str(backup)) for row in chips.loc[chips.hazard.eq('wildfire')].to_dict('records')]
    with ProcessPoolExecutor(max_workers=4) as pool:records=list(pool.map(_severity_job,jobs))
    report=config.ROOT/'reports/remediation';report.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(report/('severity_changes_'+out.name+'.csv'),index=False)
    for name,frame in [('events',events),('chips',chips)]:
        temporary=work/(name+'.reconcile.parquet');frame.to_parquet(temporary,index=False);temporary.replace(work/(name+'.parquet'))
    summary={'policy':POLICY,'pairs':len(chips),'severity_files_changed':sum(r['changed_pixels']>0 for r in records),'severity_pixels_changed':sum(r['changed_pixels'] for r in records),'high_outside_binary_after':sum(r['high_outside_binary_after'] for r in records),'quality_categories_changed':int(before_quality.ne(chips.label_quality).sum()),'date_mismatch_chips':int(chips.is_date_mismatch.sum()),'suspect_chips':int(chips.is_suspect.sum()),'censored_event_ends':int(events.event_end_censored.sum()),'primary_binary_masks_changed':False,'image_pairs_changed':False}
    atomic(report/('reconciliation_'+out.name+'.json'),json.dumps(summary,indent=2).encode());atomic(work/'reconcile_DONE',(POLICY+'\n').encode());print(json.dumps(summary),flush=True)
    return events,chips
