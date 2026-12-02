"""Window-only COG reads and atomic, resumable per-event chip production."""
from . import config
import json,math,os,time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject,Resampling,transform_bounds
from rasterio.windows import from_bounds
from shapely import wkt,geometry,ops
from shapely.prepared import prep
from pyproj import Transformer
from PIL import Image
from .http import atomic
from .stac_search import band_assets,epsg,tile,offsets,event_fingerprint
from .labels import mask_for,spectral,spatial_parts,nearby_observed
from rasterio.features import rasterize
READERS={}
PROJECTION_FALLBACKS=set()

def weak_candidate_cells(extent,limit,seed=config.SEED):
    """Uniform grid sampling without constructing a potentially continental grid."""
    xmin,ymin,xmax,ymax=extent.bounds
    c0=math.floor(xmin/2560);r0=math.floor(ymin/2560)
    nc=math.ceil(xmax/2560)-c0;nr=math.ceil(ymax/2560)-r0
    remaining=nc*nr;swaps={};rng=np.random.default_rng(seed);cells=[];prepared=prep(extent)
    # Lazy Fisher-Yates: a uniform permutation of bounding-grid indices.
    # Filtering that permutation gives a uniform permutation of eligible cells.
    while remaining and len(cells)<limit:
        index=int(rng.integers(remaining));chosen=swaps.get(index,index)
        remaining-=1;last=swaps.pop(remaining,remaining)
        if index<remaining:swaps[index]=last
        col=c0+chosen//nr;row=r0+chosen%nr
        cell=geometry.box(col*2560,row*2560,(col+1)*2560,(row+1)*2560)
        if not prepared.intersects(cell):continue
        if not prepared.covers(cell) and cell.intersection(extent).area/cell.area<.6:continue
        cells.append((0.,row,col,cell))
    return cells
def read_band(item,band,bounds,target_crs,transform,work):
    import hashlib
    key=hashlib.sha256(json.dumps([item['id'],band,bounds,str(target_crs)]).encode()).hexdigest()
    cached=work/'windows'/f'{key}.npy'
    if cached.exists():return np.load(cached,allow_pickle=False)
    asset=item['assets'][band_assets(item)[band]];href=asset['href']
    if item['_provider']=='planetary_computer':
        import planetary_computer
        href=planetary_computer.sign(href)
    dest=np.zeros((256,256),dtype='uint16')
    # Read a bounded native window, then reproject only that small array.
    # Reuse open COG handles across neighbouring windows inside each process.
    if href not in READERS:
        if len(READERS)>=256:
            old=next(iter(READERS));READERS.pop(old).close()
        READERS[href]=rasterio.open(href)
    src=READERS[href]
    if src is not None:
        source_crs=src.crs
        if source_crs is None:
            declared_shape=asset.get('proj:shape');declared_transform=asset.get('proj:transform')
            if declared_shape!=[src.height,src.width] or not declared_transform:
                raise ValueError('Missing source CRS without matching STAC grid metadata')
            from affine import Affine
            if not src.transform.almost_equals(Affine(*declared_transform[:6])):
                raise ValueError('Source transform differs from STAC grid metadata')
            source_crs=asset.get('proj:code') or asset.get('proj:epsg') or epsg(item)
            key=(item['id'],band)
            if key not in PROJECTION_FALLBACKS:
                config.decision(f'{item["id"]} {band}: GeoTIFF CRS tag absent; use STAC CRS {source_crs} after verifying exact source shape and matching affine transform.')
                PROJECTION_FALLBACKS.add(key)
        native=transform_bounds(target_crs,source_crs,*bounds,densify_pts=21)
        window=from_bounds(*native,src.transform).round_offsets().round_lengths()
        window=rasterio.windows.Window(window.col_off-2,window.row_off-2,window.width+4,window.height+4)
        if window.width>2048 or window.height>2048:raise ValueError('Unsafe source window size')
        # Clip explicitly so GDAL reuses the open dataset's decoded block cache.
        # Rasterio boundless reads construct temporary VRT sources and lose that reuse.
        try:window=window.intersection(rasterio.windows.Window(0,0,src.width,src.height))
        except rasterio.errors.WindowError:return dest
        data=src.read(1,window=window,boundless=False)
        reproject(data,dest,src_transform=src.window_transform(window),src_crs=source_crs,
            dst_transform=transform,dst_crs=target_crs,src_nodata=0,dst_nodata=0,
            resampling=Resampling.nearest if band=='SCL' else Resampling.bilinear,num_threads=1)
    cached.parent.mkdir(parents=True,exist_ok=True)
    import io
    buffer=io.BytesIO();np.save(buffer,dest,allow_pickle=False)
    atomic(cached,buffer.getvalue());return dest
def best_scene(items,bounds,crs,transform,event_date,work,preferred=None):
    candidates=[]
    geographic=geometry.box(*transform_bounds(crs,4326,*bounds))
    items=sorted(items,key=lambda i:abs((pd.Timestamp(i['properties']['datetime']).tz_localize(None)-pd.Timestamp(event_date)).total_seconds()))
    for item in items:
        if preferred and tile(item)!=preferred:continue
        if not geometry.shape(item['geometry']).intersects(geographic):continue
        try:
            scl=read_band(item,'SCL',bounds,crs,transform,work)
            clear=float((~np.isin(scl,config.INVALID_SCL)).mean())
            candidates.append((clear,-abs((pd.Timestamp(item['properties']['datetime']).tz_localize(None)-pd.Timestamp(event_date)).days),item,scl))
            if clear==1.:return candidates[-1]
        except Exception:continue
    if preferred and (not candidates or max(c[0] for c in candidates)<1-config.MAX_INVALID_FRAC):
        return best_scene(items,bounds,crs,transform,event_date,work)
    if not candidates:return None
    return max(candidates,key=lambda x:(x[0],x[1]))
def write_tif(path,array,crs,transform,descriptions=None):
    path.parent.mkdir(parents=True,exist_ok=True);data=array if array.ndim==3 else array[None]
    tmp=path.with_name(path.name+'.tmp')
    with rasterio.open(tmp,'w',driver='GTiff',height=256,width=256,count=len(data),dtype=data.dtype,
        crs=crs,transform=transform,compress='DEFLATE',predictor=2 if data.dtype==np.uint16 else 1,
        tiled=True,blockxsize=256,blockysize=256) as dst:
        dst.write(data)
        if descriptions:dst.descriptions=tuple(descriptions)
    tmp.replace(path)
def rgb(array):
    x=array[[2,1,0]].astype('float32');lo,hi=np.percentile(x,[2,98]);x=np.clip((x-lo)/max(hi-lo,1),0,1)
    return (np.moveaxis(x,0,-1)*255).astype('uint8')
def preview(path,pre,post,mask):
    p=rgb(pre);q=rgb(post);overlay=q.copy();change=mask==1;ignore=mask==255
    overlay[change]=(overlay[change]*.35+np.array([255,40,30])*.65).astype('uint8');overlay[ignore]=overlay[ignore]//3
    tmp=path.with_name(path.name+'.tmp');Image.fromarray(np.concatenate([p,q,overlay],axis=1)).save(tmp,format='JPEG',quality=88);tmp.replace(path)
def event_chips(event,work_string,output_string,budget,candidate_limit_override=None):
    work=Path(work_string);out=Path(output_string);eid=event['event_id'];checkpoint=work/'event_chips'/f'{eid}.json'
    signature=event_fingerprint(event)
    grid_policy='uniform_lazy_grid_v1' if event['label_source']=='spectral_weak' else 'expert_priority_grid'
    attempt_policy='accepted_cells_only_v2'
    sample_limit=candidate_limit_override or max(160,budget*8)
    if checkpoint.exists():
        completed=json.loads(checkpoint.read_text())
        correct_attempt_policy=event['label_source']!='cems' or completed.get('attempt_policy')==attempt_policy
        if completed.get('fingerprint')==signature and completed.get('grid_policy','expert_priority_grid')==grid_policy and correct_attempt_policy:
            finished_limit=completed.get('candidate_limit',480)
            if completed.get('candidate_exhausted',False) or finished_limit>=sample_limit:
                # An interrupted larger sampling pass can have committed samples
                # newer than its last event checkpoint. Retain those on resume.
                checkpoint_time=checkpoint.stat().st_mtime_ns
                newer_samples=any(path.stat().st_mtime_ns>checkpoint_time for path in (work/'chip_records').glob(f'{eid}_*.json'))
                if not newer_samples:return completed
                sample_limit=max(sample_limit,finished_limit)
    candidates=work/'scene_candidates'/f'{eid}.json'
    if not candidates.exists():return {'rows':[],'failures':[]}
    jobs=json.loads(candidates.read_text());rows=[];failures=[];seen=set();npos=0;nneg=0
    for path in (work/'chip_records').glob(f'{eid}_*.json'):
        saved=json.loads(path.read_text())
        saved_policy=saved.pop('_grid_policy','expert_priority_grid')
        if saved.pop('_event_fingerprint',None)!=signature or saved_policy!=grid_policy:
            for key in ('pre_path','post_path','mask_path','preview_path','severity_path'):
                if saved.get(key):(out/saved[key]).unlink(missing_ok=True)
            path.unlink(missing_ok=True);continue
        if all((out/saved[k]).exists() for k in ('pre_path','post_path','mask_path','preview_path')):
            rows.append(saved);seen.add((saved['epsg'],int(saved['bounds_bottom']//2560),int(saved['bounds_left']//2560)))
            npos+=int(saved['is_positive']);nneg+=int(not saved['is_positive'])
    # CEMS polygons guide positive sampling; distant unchanged cells remain negatives.
    exhausted=True
    phases=('positive','negative') if event['label_source']=='spectral_weak' else ('all',)
    for phase,job in [(phase,job) for phase in phases for job in jobs]:
        if len(rows)>=budget:exhausted=False;break
        if phase=='negative' and nneg>=max(3,npos//2):break
        if phase=='positive' and npos>=config.MAX_POS_PER_EVENT:continue
        crs=epsg(job['pre'][0]);project=Transformer.from_crs(4326,crs,always_xy=True).transform
        inverse=Transformer.from_crs(crs,4326,always_xy=True).transform
        extent=ops.transform(project,wkt.loads(job['aoi']['extent']))
        observed=ops.transform(project,wkt.loads(job['aoi']['geometry'])) if job['aoi'].get('geometry') else None
        parts,tree=spatial_parts(observed) if observed is not None else ([],None)
        xmin,ymin,xmax,ymax=extent.bounds
        # Safety bound for huge catalog polygons; does not read full scenes.
        candidate_limit=sample_limit
        if observed is None:
            candidates=weak_candidate_cells(extent,candidate_limit)
            if len(candidates)>=candidate_limit:exhausted=False
        else:
            cells=[];prepared_extent=prep(extent)
            for col in range(math.floor(xmin/2560),math.ceil(xmax/2560)):
                for row in range(math.floor(ymin/2560),math.ceil(ymax/2560)):
                    cell=geometry.box(col*2560,row*2560,(col+1)*2560,(row+1)*2560)
                    if not prepared_extent.intersects(cell):continue
                    if not prepared_extent.covers(cell) and cell.intersection(extent).area/cell.area<.6:continue
                    overlap=float(any(cell.intersection(parts[int(i)]).area>0 for i in tree.query(cell))) if tree is not None else 0.
                    cells.append((overlap,row,col,cell))
            rng=np.random.default_rng(config.SEED);rng.shuffle(cells)
            cells.sort(key=lambda c:c[0]>0,reverse=True)
            candidates=[c for c in cells if c[0]>0][:candidate_limit]+[c for c in cells if c[0]==0][:max(20,budget*2)]
        for overlap,row,col,cell in candidates:
            if len(rows)>=budget:break
            if phase=='positive' and npos>=config.MAX_POS_PER_EVENT:break
            if phase=='negative' and nneg>=max(3,npos//2):break
            if observed is not None and overlap>0 and npos>=config.MAX_POS_PER_EVENT:continue
            if observed is not None and overlap==0 and nneg>=max(3,int(npos*.5)):continue
            if (crs,row,col) in seen:continue
            cid=f'{eid}_{row}_{col}';bounds=cell.bounds
            transform=from_origin(bounds[0],bounds[3],10,10)
            paths={};severity_path=''
            try:
                pre=best_scene(job['pre'],bounds,crs,transform,event['event_start'],work)
                if pre is None:
                    failures.append({'chip_id':cid,'error':'NoReadablePreScene','message':'All SCL window reads failed'});continue
                if pre[0]<1-config.MAX_INVALID_FRAC:continue
                post=best_scene(job['post'],bounds,crs,transform,event['event_start'],work,preferred=tile(pre[2]))
                if post is None:
                    failures.append({'chip_id':cid,'error':'NoReadablePostScene','message':'All SCL window reads failed'});continue
                if post[0]<1-config.MAX_INVALID_FRAC:continue
                pitem=pre[2];qitem=post[2]
                ps,po,pboa=offsets(pitem);qs,qo,qboa=offsets(qitem)
                if observed is None:
                    # The exact weak rule needs two bands per date, not all ten.
                    relevant=('B08','B12') if event['hazard']=='wildfire' else ('B03','B11')
                    partial_pre=np.zeros((11,256,256),dtype='uint16');partial_post=partial_pre.copy()
                    for band in relevant:
                        index=config.BANDS.index(band)
                        partial_pre[index]=read_band(pitem,band,bounds,crs,transform,work)
                        partial_post[index]=read_band(qitem,band,bounds,crs,transform,work)
                    baseline,_=spectral(partial_pre,partial_post,event['hazard'],ps,po,qs,qo)
                    valid=(~np.isin(pre[3],config.INVALID_SCL))&(~np.isin(post[3],config.INVALID_SCL))
                    valid&=rasterize([(extent,1)],out_shape=(256,256),transform=transform,fill=0).astype(bool)
                    for band in relevant:
                        index=config.BANDS.index(band);valid&=(partial_pre[index]>0)&(partial_post[index]>0)
                    approximate=float((baseline&valid).mean())
                    if (1-valid.mean())>.4:continue
                    if 0<approximate<.01:continue
                    if phase=='positive' and approximate==0:continue
                    if approximate>=.01 and npos>=config.MAX_POS_PER_EVENT:continue
                    if approximate==0 and nneg>=max(3,int(config.MAX_POS_PER_EVENT*.5)):continue
                p=np.stack([read_band(pitem,b,bounds,crs,transform,work) if b!='SCL' else pre[3] for b in config.BANDS])
                q=np.stack([read_band(qitem,b,bounds,crs,transform,work) if b!='SCL' else post[3] for b in config.BANDS])
                local_observed=nearby_observed(parts,tree,cell) if tree is not None else None
                mask,severity,iou=mask_for(p,q,event['hazard'],transform,extent,local_observed,(ps,po,qs,qo))
                ignore=float((mask==255).mean());change=float((mask==1).mean());positive=change>=.01
                if ignore>.4:continue
                if not positive and change>0:continue
                if phase=='positive' and not positive:continue
                if phase=='negative' and positive:continue
                if positive and npos>=config.MAX_POS_PER_EVENT:continue
                if not positive and nneg>=max(3,int(config.MAX_POS_PER_EVENT*.5)):continue
                clear=(mask!=255)
                if not clear.any() or any(not 100<=float(np.median(a[2][clear]))<=6000 for a in (p,q)):continue
                paths={'pre_path':f'images/pre/{cid}.tif','post_path':f'images/post/{cid}.tif','mask_path':f'masks/{cid}.tif','preview_path':f'previews/{cid}.jpg'}
                for key,array in [('pre_path',p),('post_path',q),('mask_path',mask)]:write_tif(out/paths[key],array,crs,transform,config.BANDS if key!='mask_path' else None)
                preview(out/paths['preview_path'],p,q,mask)
                severity_path=''
                if event['hazard']=='wildfire':
                    severity_path=f'masks_severity/{cid}.tif';write_tif(out/severity_path,severity,crs,transform)
                centroid=ops.transform(inverse,cell.centroid);pdate=pitem['properties']['datetime'][:10];qdate=qitem['properties']['datetime'][:10]
                gap=abs((pd.Timestamp(qdate)-pd.Timestamp(job['aoi']['post_date'])).days) if job['aoi'].get('post_date') else None
                label_source='cems' if observed is not None else 'spectral_weak';quality='date_mismatch' if gap is not None and gap>5 else ('expert' if observed is not None else 'weak')
                attribution=config.ATTRIBUTION
                for year in sorted({pdate[:4],qdate[:4]}-{'2026'}):attribution+=f'; Contains modified Copernicus Sentinel data {year}'
                catalogs=json.loads(event.get('sources','[]'))
                if 'gdacs' in catalogs:attribution+='; GDACS derived event metadata'
                if 'eonet' in catalogs:attribution+='; NASA EONET derived event metadata'
                if observed is not None:attribution+=f"; Copernicus Emergency Management Service (© 2026 European Union), {job['aoi'].get('activation_code',event['emsr_code'])}, {job['aoi'].get('aoi_name','')} (AOI{job['aoi']['aoi']:02d}): {job['aoi']['product_type']} product {job['aoi']['product_id']}"
                rows.append(dict(chip_id=cid,event_id=eid,hazard=event['hazard'],pre_scene_id=pitem['id'],post_scene_id=qitem['id'],
                    pre_date=pdate,post_date=qdate,days_pre_to_event=(pd.Timestamp(event['event_start'])-pd.Timestamp(pdate)).days,
                    days_event_to_post=(pd.Timestamp(qdate)-pd.Timestamp(event['event_start'])).days,epsg=crs,
                    bounds_left=bounds[0],bounds_bottom=bounds[1],bounds_right=bounds[2],bounds_top=bounds[3],
                    lon=centroid.x,lat=centroid.y,change_frac=change,ignore_frac=ignore,pre_clear_frac=pre[0],post_clear_frac=post[0],
                    label_source=label_source,label_quality=quality,is_date_mismatch=bool(gap is not None and gap>5),is_suspect=False,label_date_gap_days=gap,baseline_iou_vs_label=iou,is_positive=positive,
                    cems_product_id=job['aoi'].get('product_id',''),label_image_date=job['aoi'].get('post_date'),label_sensor=job['aoi'].get('sensor',''),
                    pre_boa_offset=pboa,post_boa_offset=qboa,pre_scale=ps,post_scale=qs,pre_offset=po,post_offset=qo,
                    severity_path=severity_path,attribution=attribution,**paths))
                npos+=int(positive);nneg+=int(not positive)
                seen.add((crs,row,col))
                # Persist every finished sample, so an interrupted event also resumes.
                atomic(work/'chip_records'/f'{cid}.json',json.dumps(dict(rows[-1],_event_fingerprint=signature,_grid_policy=grid_policy)).encode())
            except Exception as e:
                for relative in list(paths.values())+([severity_path] if severity_path else []):
                    failed=out/relative;failed.unlink(missing_ok=True);failed.with_name(failed.name+'.tmp').unlink(missing_ok=True)
                failures.append({'chip_id':cid,'error':type(e).__name__,'message':str(e)[:250]})
    # Enforce the requested per-event negative ratio after positive availability is known.
    keep_neg=max(3,int(npos*.5));negative=[r for r in rows if not r['is_positive']]
    drop={r['chip_id'] for r in negative[keep_neg:]}
    for r in rows:
        if r['chip_id'] in drop:
            for key in ('pre_path','post_path','mask_path','preview_path','severity_path'):
                if r.get(key):(out/r[key]).unlink(missing_ok=True)
    rows=[r for r in rows if r['chip_id'] not in drop]
    result={'rows':rows,'failures':failures,'fingerprint':signature,'grid_policy':grid_policy,
        'candidate_limit':sample_limit,'candidate_exhausted':exhausted if event['label_source']=='spectral_weak' else False,
        'attempt_policy':attempt_policy}
    atomic(checkpoint,json.dumps(result).encode());return result

def sampled_frame(rows):
    frame=pd.DataFrame(rows)
    if frame.empty:return frame
    frame=frame.sort_values(['label_source','event_id','chip_id'],kind='stable')
    frame=frame.drop_duplicates(['epsg','bounds_left','bounds_top'])
    keep=[]
    for _,group in frame.groupby('event_id',sort=False):
        positives=group[group.is_positive];negatives=group[~group.is_positive]
        keep.extend(positives.index);keep.extend(negatives.head(max(3,len(positives)//2)).index)
    return frame.loc[frame.index.isin(keep)].copy()

def remove_unindexed_files(frame,out):
    assert out.resolve().is_relative_to(config.ROOT.resolve())
    columns=('pre_path','post_path','mask_path','preview_path','severity_path')
    expected={value for column in columns for value in frame[column].fillna('') if value}
    for folder in ('images/pre','images/post','masks','masks_severity','previews'):
        for path in (out/folder).rglob('*'):
            if path.is_file() and path.relative_to(out).as_posix() not in expected:
                assert path.resolve().is_relative_to(out.resolve())
                path.unlink()

def weak_collection_targets_met(rows,events):
    if not rows:return False
    frame=sampled_frame(rows)
    active=events[events.event_id.isin(frame.event_id)]
    return (len(frame)>=4000 and frame.event_id.nunique()>=150
        and active.loc[active.country_iso3!='UNK','country_iso3'].nunique()>=25
        and frame.hazard.eq('flood').sum()>=1000 and frame.hazard.eq('wildfire').sum()>=1000)

def prioritize_extensions(extensions,rows,events):
    needed_hazards={hazard for hazard in ('flood','wildfire') if sum(row['hazard']==hazard for row in rows)<1000}
    active_ids={row['event_id'] for row in rows}
    active_countries=set(events.loc[events.event_id.isin(active_ids)&events.country_iso3.ne('UNK'),'country_iso3'])
    return sorted(extensions,key=lambda pair:(pair[1]['hazard'] not in needed_hazards if needed_hazards else False,
        len(active_countries)<25 and (pair[1]['country_iso3'] in active_countries or pair[1]['country_iso3']=='UNK'),
        len(active_ids)<150 and pair[1]['event_id'] in active_ids,-pair[0],pair[1]['event_id']))
def build(events,work,out,quick=False):
    if (work/'chips_DONE').exists():return pd.read_parquet(work/'chips.parquet')
    for unfinished in out.rglob('*.tmp'):
        if unfinished.is_file() and unfinished.resolve().is_relative_to(config.ROOT):unfinished.unlink()
    for folder in ('images/pre','images/post','masks','masks_severity','previews'):(out/folder).mkdir(parents=True,exist_ok=True)
    chosen=events[events.excluded_reason==''].to_dict('records');rows=[];failures=[];total_bytes=0
    budgets=[5,1,1] if quick else [60]*len(chosen)
    with ProcessPoolExecutor(max_workers=4) as pool:
        # Reserve capacity for every running task, and refill freed worker slots.
        next_index=0;pending={};cap=30 if quick else config.MAX_CHIPS_TOTAL
        while next_index<len(chosen) or pending:
            while next_index<len(chosen) and len(pending)<4:
                reserved=sum(pending.values());remaining=cap-len(rows)-reserved
                budget=min(budgets[next_index],remaining)
                if budget<=0:break
                if total_bytes+(reserved+budget)*2400000>config.MAX_TOTAL_GB*1e9-50000000:break
                e=chosen[next_index]
                candidate_limit=config.WEAK_FIRST_CANDIDATES if not quick and e['label_source']=='spectral_weak' else None
                future=pool.submit(event_chips,e,str(work),str(out),budget,candidate_limit)
                pending[future]=budget;next_index+=1
            if not pending:break
            completed,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in completed:
                result=future.result();pending.pop(future)
                rows+=result['rows'];failures+=result['failures']
                print(f'Completed {len(rows)} chip pairs; {len(failures)} failed candidates',flush=True)
            total_bytes=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
        # Cover the complete catalog first; then extend the most productive AOIs.
        # The expert fraction cannot improve by adding weak labels and is audited
        # separately in the report rather than changing any label provenance.
        if not quick:
            for candidate_limit in config.WEAK_EXTENDED_CANDIDATES:
                if weak_collection_targets_met(rows,events):break
                extensions=[]
                for event in chosen:
                    if event['label_source']!='spectral_weak':continue
                    checkpoint=work/'event_chips'/f"{event['event_id']}.json"
                    if not checkpoint.exists():continue
                    result=json.loads(checkpoint.read_text())
                    if result.get('candidate_exhausted') or result.get('candidate_limit',480)>=candidate_limit:continue
                    existing=[row for row in rows if row['event_id']==event['event_id']]
                    if len(existing)>=60:continue
                    positives=sum(row['is_positive'] for row in existing)
                    extensions.append((positives,event))
                extensions=prioritize_extensions(extensions,rows,events)
                print(f'Extending {len(extensions)} weak events to {candidate_limit} candidates as needed',flush=True)
                next_extension=0;pending={}
                while next_extension<len(extensions) or pending:
                    while next_extension<len(extensions) and len(pending)<4 and not weak_collection_targets_met(rows,events):
                        extensions[next_extension:]=prioritize_extensions(extensions[next_extension:],rows,events)
                        event=extensions[next_extension][1];next_extension+=1
                        old_count=sum(row['event_id']==event['event_id'] for row in rows)
                        reserved=sum(budget-old for _,budget,old in pending.values())
                        remaining=cap-len(rows)-reserved
                        budget=min(60,old_count+remaining)
                        if budget<=old_count:continue
                        if total_bytes+(reserved+budget-old_count)*2400000>config.MAX_TOTAL_GB*1e9-50000000:continue
                        future=pool.submit(event_chips,event,str(work),str(out),budget,candidate_limit)
                        pending[future]=(event['event_id'],budget,old_count)
                    if not pending:break
                    completed,_=wait(pending,return_when=FIRST_COMPLETED)
                    for future in completed:
                        result=future.result();eid,_,_=pending.pop(future)
                        rows=[row for row in rows if row['event_id']!=eid]+result['rows']
                        failures=[failure for failure in failures if not failure['chip_id'].startswith(eid+'_')]+result['failures']
                        print(f'Completed {len(rows)} chip pairs after candidate extension',flush=True)
                    total_bytes=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
    # Remove identical windows from overlapping activations.
    frame=pd.DataFrame(rows)
    if frame.empty:raise RuntimeError('No quality-approved chips; inspect source availability and candidate failures')
    kept=sampled_frame(rows)
    for r in frame[~frame.chip_id.isin(kept.chip_id)].to_dict('records'):
        for key in ('pre_path','post_path','mask_path','preview_path','severity_path'):
            if r.get(key):(out/r[key]).unlink(missing_ok=True)
    frame=kept
    if quick:
        sizes=frame.groupby('event_id').size().sort_values(ascending=False)
        if len(sizes)!=3:raise RuntimeError('Quick build needs three usable events; counts: '+str(sizes.to_dict()))
        # Match event-level split targets by subsampling the two smaller events.
        largest=sizes.index[0];small=max(1,round(sizes.iloc[0]*.15/.7));keep=[]
        for eid,group in frame.groupby('event_id',sort=False):
            limit=len(group) if eid==largest else min(small,len(group))
            group=group.sort_values('is_positive',ascending=False,kind='stable');keep.extend(group.head(limit).chip_id)
        removed=frame[~frame.chip_id.isin(keep)]
        for r in removed.to_dict('records'):
            for key in ('pre_path','post_path','mask_path','preview_path','severity_path'):
                if r.get(key):(out/r[key]).unlink(missing_ok=True)
        frame=frame[frame.chip_id.isin(keep)].copy()
    remove_unindexed_files(frame,out)
    frame.to_parquet(work/'chips.parquet',index=False)
    pd.DataFrame(failures,columns=['chip_id','error','message']).drop_duplicates().to_csv(config.ROOT/'reports'/('chip_failures_quick.csv' if quick else 'chip_failures.csv'),index=False)
    atomic(work/'chips_DONE',b'complete\n');atomic(work/'labels_DONE',b'labels rasterised during aligned chip generation\n')
    return frame
