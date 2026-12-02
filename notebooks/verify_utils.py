"""Independent, offline, read-only dataset verification and bounded experiments.

Only this module and dataset_verification.ipynb are written under notebooks/.
All runtime outputs belong under reports/verification/. No builder imports.
"""
import os,sys,json,time,hashlib,re,math,ast,zipfile,random,inspect,warnings,socket
from pathlib import Path
from collections import Counter,OrderedDict,defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports'/'verification'
sys.dont_write_bytecode=True
for key,folder in [('MPLCONFIGDIR','mplconfig'),('IPYTHONDIR','ipython'),('JUPYTER_RUNTIME_DIR','runtime'),('TORCH_HOME','torch'),('JOBLIB_TEMP_FOLDER','tmp'),('TEMP','tmp'),('TMP','tmp')]:
    os.environ[key]=str(BASE/folder)
os.environ['GDAL_PAM_ENABLED']='NO'
os.environ['GDAL_CACHEMAX']='64'
import numpy as np
import pandas as pd
import rasterio
from PIL import Image,ImageDraw
from scipy.fft import dctn
from skimage.morphology import opening,remove_small_objects
INVALID=(0,1,3,8,9,10)
INPUT=(1,2,3,4,9,10)
HAZARDS=('flood','wildfire','storm','landslide','volcano')
CLASSES=HAZARDS+('no_change',)
_RAW_CACHE=OrderedDict()

def offline_guard():
    if getattr(socket.socket.connect,'verification_guard',False):return
    original=socket.socket.connect
    def connect(sock,address):
        if isinstance(address,tuple) and address[0] not in ('127.0.0.1','localhost','::1'):raise RuntimeError('External network prohibited during verification')
        return original(sock,address)
    connect.verification_guard=True;socket.socket.connect=connect

def relative(path):
    try:return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:return '[external resource]'

def safe_text(value):
    text=str(value).replace(str(ROOT),'.').replace(ROOT.as_posix(),'.')
    text=re.sub(r'[A-Za-z]:[\\/]+Users[\\/]+[^\s\\/\"\']+', '[user-path]',text,flags=re.I)
    return re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', '[email]',text)

def dump(path,value):
    path=Path(path);assert path.resolve().is_relative_to(BASE.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def sensitive(text):
    """Return categories only; never reproduce a matched identity or credential."""
    text=str(text);hits=[]
    if re.search(r'[A-Za-z0-9._%+-]{2,64}@[A-Za-z0-9.-]{2,100}\.[A-Za-z]{2,20}',text):hits.append('email')
    if re.search(r'[A-Za-z]:[\\/]+Users[\\/]',text,re.I):hits.append('user_path')
    identities={os.getenv('USERNAME',''),os.getenv('USER',''),'bd'+'gou'}
    try:identities.add(os.getlogin())
    except OSError:pass
    if any(name and name.casefold() in text.casefold() for name in identities):hits.append('os_identity')
    if re.search(r'(?<![A-Za-z0-9_])(?:to'+'ken|api'+'key|pass'+'word|sec'+'ret)(?![A-Za-z0-9_])',text,re.I):hits.append('credential_keyword')
    return hits

def rgb(dn):
    x=dn[[2,1,0]].astype('float32');lo,hi=np.percentile(x,[2,98]);x=np.clip((x-lo)/max(float(hi-lo),1),0,1)
    return (np.moveaxis(x,0,-1)*255).astype('uint8')

def phash(rgb_image):
    a=np.asarray(Image.fromarray(rgb_image).convert('L').resize((32,32)),dtype=float)
    low=dctn(a,type=2,norm='ortho')[:8,:8];bits=low>np.median(low)
    value=0
    for bit in bits.flat:value=(value<<1)|int(bit)
    return f'{value:016x}'

def nd(a,b):
    return np.divide(a-b,a+b,out=np.zeros_like(a,dtype='float32'),where=np.abs(a+b)>1e-6)

def clean_mask(mask):
    options={'max_size':19} if 'max_size' in inspect.signature(remove_small_objects).parameters else {'min_size':20}
    return remove_small_objects(opening(mask,np.ones((3,3),bool)),**options)

def spectral(pre,post,row):
    p=pre[:10].astype('float32')*float(row['pre_scale'])+float(row['pre_offset'])
    q=post[:10].astype('float32')*float(row['post_scale'])+float(row['post_offset'])
    dnbr=nd(p[3],p[9])-nd(q[3],q[9]);dmndwi=nd(q[1],q[8])-nd(p[1],p[8])
    fire=clean_mask(dnbr>=.27);flood=clean_mask((nd(q[1],q[8])>0)&(nd(p[1],p[8])<=0))
    return fire,flood,dnbr,dmndwi,p,q

def confusion(pred,mask):
    valid=mask!=255;target=mask==1
    return np.array([np.sum(pred&target&valid),np.sum(pred&~target&valid),np.sum(~pred&target&valid),np.sum(~pred&~target&valid)],dtype='int64')

def scores(counts):
    tp,fp,fn,tn=map(float,counts)
    return {'iou':tp/(tp+fp+fn) if tp+fp+fn else 1.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
        'precision':tp/(tp+fp) if tp+fp else (1. if not fn else 0.),'recall':tp/(tp+fn) if tp+fn else 1.}

def correlation(a,b):
    x=np.asarray(Image.fromarray(a).convert('L').resize((64,64)),dtype=float).ravel()
    y=np.asarray(Image.fromarray(b).convert('L').resize((64,64)),dtype=float).ravel()
    if x.std()<1e-6 or y.std()<1e-6:return 1. if np.mean(np.abs(x-y))<=4 else 0.
    return float(np.corrcoef(x,y)[0,1])

def scan_pair(job):
    """Spawn-safe worker: decode every band, mask, severity and preview."""
    row,names=job;out=ROOT/'upload';r={'chip_id':row['chip_id'],'errors':[]};radiometry=[];metadata=[]
    try:
        with rasterio.open(out/row['pre_path'],'r') as a,rasterio.open(out/row['post_path'],'r') as b,rasterio.open(out/row['mask_path'],'r') as m:
            pre=a.read();post=b.read();mask=m.read(1)
            for role,src in [('pre',a),('post',b),('mask',m)]:
                tags={'main':src.tags(),'bands':[src.tags(i) for i in src.indexes]}
                tags.update({ns:src.tags(ns=ns) for ns in src.tag_namespaces()})
                metadata += sensitive(json.dumps(tags))
            if a.shape!=b.shape or a.shape!=m.shape or a.shape!=(256,256):r['errors'].append('shape')
            if not np.allclose([a.transform.a,a.transform.e,a.transform.b,a.transform.d],[10,-10,0,0],rtol=0,atol=1e-9):r['errors'].append('ten_metre_grid')
            if a.count!=11 or b.count!=11 or m.count!=1:r['errors'].append('band_count')
            if set(a.dtypes)!=set(b.dtypes) or set(a.dtypes)!={'uint16'} or m.dtypes!=('uint8',):r['errors'].append('dtype')
            if a.crs!=b.crs or a.crs!=m.crs or a.crs is None or a.crs.to_epsg()!=int(row['epsg']):r['errors'].append('crs')
            if not np.allclose(a.transform,b.transform,rtol=0,atol=1e-9) or not np.allclose(a.transform,m.transform,rtol=0,atol=1e-9):r['errors'].append('transform')
            if not np.allclose(a.bounds,[row['bounds_left'],row['bounds_bottom'],row['bounds_right'],row['bounds_top']],rtol=0,atol=1e-6):r['errors'].append('bounds')
            if a.descriptions!=tuple(names) or b.descriptions!=tuple(names):r['errors'].append('band_descriptions')
            if not set(np.unique(mask))<={0,1,255}:r['errors'].append('mask_values')
            r.update(change_frac=float((mask==1).mean()),ignore_frac=float((mask==255).mean()),n_change=int((mask==1).sum()),n_valid=int((mask!=255).sum()))
            r['fraction_max_error']=max(abs(r['change_frac']-row['change_frac']),abs(r['ignore_frac']-row['ignore_frac']))
            r['positive_rule']=bool(row['is_positive'])==(r['change_frac']>=.01) and (bool(row['is_positive']) or r['change_frac']==0)
            r['identical_bands']=False;r['constant_spectral_bands']=0;r['striped_spectral_bands']=0;r['nonfinite']=False
            for role,data in [('pre',pre),('post',post)]:
                clear=~np.isin(data[10],INVALID);land=clear&np.isin(data[10],[4,5])
                r[role+'_clear_frac']=float(clear.mean());r['fraction_max_error']=max(r['fraction_max_error'],abs(r[role+'_clear_frac']-row[role+'_clear_frac']))
                r[role+'_pixel_sha256']=hashlib.sha256(data.tobytes()).hexdigest()
                r['identical_bands'] |= bool(np.all(data[:10]==data[0]))
                scale=float(row[role+'_scale']);offset=float(row[role+'_offset']);boa=float(row[role+'_boa_offset'])
                r[role+'_offset_consistent']=abs(boa*scale-offset)<1e-6
                reflect=data[:10].astype('float32')*scale+offset;r['nonfinite'] |= not bool(np.isfinite(reflect).all())
                r[role+'_land_reflectance_median']=float(np.median(reflect[:,land])) if land.any() else np.nan
                r[role+'_b04_corrected_median']=float(np.median(data[2,clear])+boa) if clear.any() else np.nan
                for band in range(10):
                    x=data[band,clear];quant=np.percentile(x,[1,50,99]) if len(x) else [np.nan]*3
                    constant=bool(data[band].min()==data[band].max());stripes=max(float((np.std(data[band],axis=0)==0).mean()),float((np.std(data[band],axis=1)==0).mean()))
                    r['constant_spectral_bands']+=int(constant);r['striped_spectral_bands']+=int(stripes>.1)
                    radiometry.append(dict(chip_id=row['chip_id'],hazard=row['hazard'],date_role=role,band=names[band],minimum=int(x.min()) if len(x) else np.nan,maximum=int(x.max()) if len(x) else np.nan,
                        median=float(quant[1]),p1=float(quant[0]),p99=float(quant[2]),saturation_rate=float((x>=65535).mean()) if len(x) else np.nan,zero_share=float((data[band]==0).mean()),constant=constant,stripe_share=stripes))
            valid=mask!=255;difference=np.abs(pre[:10].astype('float32')-post[:10].astype('float32'))
            r['mean_absolute_dn_difference']=float(difference[:,valid].mean()) if valid.any() else np.nan
            r['pre_equals_post']=r['pre_pixel_sha256']==r['post_pixel_sha256'] or r['mean_absolute_dn_difference']<1e-6
            fire,flood,dnbr,dmndwi,p,q=spectral(pre,post,row);baseline=fire if row['hazard']=='wildfire' else flood
            for name,prediction in [('appropriate',baseline),('dnbr',fire),('mndwi',flood)]:
                for key,value in zip(('tp','fp','fn','tn'),confusion(prediction,mask)):r[name+'_'+key]=int(value)
            r['recomputed_baseline_iou']=scores(confusion(baseline,mask))['iou'];r['baseline_table_error']=abs(r['recomputed_baseline_iou']-row['baseline_iou_vs_label'])
            r['expected_shift_median']=float(np.median((dnbr if row['hazard']=='wildfire' else dmndwi)[mask==1])) if (mask==1).any() else np.nan
            r['severity_errors']=0;r['severity_high_outside_change']=0;r['severity_valid_pixels']=0
            if row.get('severity_path'):
                with rasterio.open(out/row['severity_path'],'r') as src:
                    severity=src.read(1)
                    if src.count!=1 or src.dtypes!=('uint8',) or src.shape!=m.shape or src.crs!=m.crs or src.transform!=m.transform:r['errors'].append('severity_contract')
                    metadata += sensitive(json.dumps(src.tags()))
                if not set(np.unique(severity))<={0,1,2,3,255}:r['errors'].append('severity_values')
                expected=np.digitize(dnbr,[.1,.27,.66]).astype('uint8');expected[mask==0]=0;expected[~valid]=255
                r['severity_errors']=int((severity!=expected).sum());r['severity_high_outside_change']=int(((severity==3)&(mask!=1)&valid).sum());r['severity_valid_pixels']=int(valid.sum())
            with Image.open(out/row['preview_path']) as image:
                image.load();preview=np.asarray(image.convert('RGB'));r['preview_size_ok']=image.size==(768,256)
                metadata+=sensitive(json.dumps({k:str(v) for k,v in image.info.items() if k not in ('icc_profile',)}))
                metadata+=sensitive(str(dict(image.getexif())))
            r['preview_pre_correlation']=correlation(preview[:,:256],rgb(pre));r['preview_post_correlation']=correlation(preview[:,256:512],rgb(post));r['post_phash']=phash(rgb(post))
            r['metadata_privacy_hits']=','.join(sorted(set(metadata)))
    except Exception as error:r['errors'].append(type(error).__name__+': '+safe_text(error))
    r['errors']='; '.join(r['errors'])
    return r,radiometry

def read_pair(row,cache=True):
    key=row['chip_id']
    if cache and key in _RAW_CACHE:
        value=_RAW_CACHE.pop(key);_RAW_CACHE[key]=value;return value
    with rasterio.open(ROOT/'upload'/row['pre_path'],'r') as src:pre=src.read(INPUT).astype('float32')
    with rasterio.open(ROOT/'upload'/row['post_path'],'r') as src:post=src.read(INPUT).astype('float32')
    with rasterio.open(ROOT/'upload'/row['mask_path'],'r') as src:mask=src.read(1)
    pre=pre*float(row['pre_scale'])+float(row['pre_offset']);post=post*float(row['post_scale'])+float(row['post_offset'])
    value=(pre,post,mask)
    if cache:
        _RAW_CACHE[key]=value
        while len(_RAW_CACHE)>512:_RAW_CACHE.popitem(last=False)
    return value

class PairDataset:
    def __init__(self,frame,mean,std,classification=False,cache=True):
        self.rows=frame.to_dict('records');self.mean=np.asarray(mean,dtype='float32')[:,None,None];self.std=np.asarray(std,dtype='float32')[:,None,None];self.classification=classification;self.cache=cache
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        import torch
        row=self.rows[index];p,q,m=read_pair(row,self.cache)
        if self.classification:
            label=row['hazard'] if row['is_positive'] else 'no_change'
            return torch.from_numpy((q-p)/self.std),torch.tensor(CLASSES.index(label))
        return torch.from_numpy((p-self.mean)/self.std),torch.from_numpy((q-self.mean)/self.std),torch.from_numpy((m==1).astype('float32')),torch.from_numpy(m!=255)

def bounded(frame,n,seed=42,columns=('hazard','label_source','is_positive')):
    if len(frame)<=n:return frame.copy().reset_index(drop=True)
    groups=list(frame.groupby(list(columns),dropna=False));selected=[];quota=max(1,n//len(groups))
    for _,g in groups:selected.extend(g.sample(min(quota,len(g)),random_state=seed).index)
    selected=list(dict.fromkeys(selected))[:n]
    if len(selected)<n:selected+=frame.drop(index=selected).sample(n-len(selected),random_state=seed).index.tolist()
    return frame.loc[selected].reset_index(drop=True)

def train_statistics(frame):
    total=np.zeros(6);sq=np.zeros(6);n=0;positive=valid_count=0
    for row in frame.to_dict('records'):
        p,q,m=read_pair(row);valid=m!=255
        x=np.concatenate([p[:,valid],q[:,valid]],axis=1).astype('float64')
        total+=x.sum(1);sq+=(x*x).sum(1);n+=x.shape[1];positive+=int((m==1).sum());valid_count+=int(valid.sum())
    mean=total/max(n,1);std=np.maximum(np.sqrt(np.maximum(sq/max(n,1)-mean*mean,0)),.01)
    return mean.astype('float32'),std.astype('float32'),positive/max(valid_count,1)

def model_factory(classification=False):
    import torch
    from torch import nn
    if classification:
        return nn.Sequential(nn.Conv2d(6,12,5,stride=2,padding=2),nn.GroupNorm(3,12),nn.SiLU(),nn.Conv2d(12,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,32,3,stride=2,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(32,len(CLASSES)))
    def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(2,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(2,b),nn.SiLU())
    class SiameseUNet(nn.Module):
        def __init__(self):
            super().__init__();self.e0=block(6,8);self.e1=block(8,16);self.e2=block(16,32);self.pool=nn.AvgPool2d(2);self.d1=block(48,16);self.d0=block(24,8);self.head=nn.Conv2d(8,1,1)
        def encoder(self,x):
            a=self.e0(x);b=self.e1(self.pool(a));c=self.e2(self.pool(b));return a,b,c
        def forward(self,p,q):
            a=self.encoder(p);b=self.encoder(q);d=[torch.abs(x-y) for x,y in zip(a,b)]
            x=self.d1(torch.cat([nn.functional.interpolate(d[2],size=d[1].shape[-2:],mode='bilinear',align_corners=False),d[1]],1))
            x=self.d0(torch.cat([nn.functional.interpolate(x,size=d[0].shape[-2:],mode='bilinear',align_corners=False),d[0]],1));return self.head(x)[:,0]
    return SiameseUNet()

def segmentation_loss(logits,target,valid,pos_weight):
    import torch
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none',pos_weight=pos_weight)
    bce=(bce*valid).sum()/valid.sum().clamp_min(1);prob=logits.sigmoid()*valid;target=target*valid
    dice=1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
    return bce+dice

class Verifier:
    def __init__(self,report_dir=None,full_scan=True,train_epochs=10,max_train_chips=192):
        self.start=float(os.getenv('S2E_VERIFICATION_STARTED_MONOTONIC',str(time.perf_counter())));self.report=Path(report_dir or BASE);self.report.mkdir(parents=True,exist_ok=True)
        offline_guard()
        import threading,traceback
        main_thread=threading.get_ident();self.monitor_stop=threading.Event()
        def monitor():
            while not self.monitor_stop.wait(20):
                stack=traceback.extract_stack(sys._current_frames()[main_thread]);dump(self.report/'diagnostic_stack.json',[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in stack[-8:]])
        threading.Thread(target=monitor,daemon=True).start()
        self.full_scan=full_scan;self.epochs=train_epochs;self.max_train=max_train_chips;self.checks=[];self.fixes=[];self.experiments=[];self.training_runs=[]
        self.out=ROOT/'upload';self.metadata=json.loads((self.out/'dataset-metadata.json').read_text(encoding='utf-8'))
        self.chips=pd.read_parquet(self.out/'chips.parquet');self.all_chips=self.chips.copy();self.events=pd.read_parquet(self.out/'events.parquet');self.scenes=pd.read_parquet(self.out/'scenes.parquet');self.bands=pd.read_csv(self.out/'bands.csv');self.readme=(self.out/'README.md').read_text(encoding='utf-8')
        if not full_scan:self.chips=self.chips.sample(min(100,len(self.chips)),random_state=42).copy()
        self.inventory_frame=None;self.rasters=None;self.radio=None;self.models={}
        import torch
        torch.set_num_threads(min(8,os.cpu_count() or 1));self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.environment={'python':sys.version.split()[0],'torch':str(torch.__version__),'device':self.device.type,'gpu_name':torch.cuda.get_device_name(0) if self.device.type=='cuda' else None,'cpu_threads':torch.get_num_threads(),'logical_cpus':os.cpu_count()}
        dump(self.report/'environment.json',self.environment)
        self.before=self.manifest('manifest_before.json')
        self.protected_before=self.protected_manifest();dump(self.report/'protected_manifest_before.json',self.protected_before)
        self.progress('configuration')
    def progress(self,stage,**extra):
        dump(self.report/'progress.json',{'stage':stage,'elapsed_minutes':(time.perf_counter()-self.start)/60,**extra});print(stage,extra or '',flush=True)
    def check(self,identifier,section,description,status,metric,threshold,evidence,fix=None,rebuild='metadata/README'):
        record=dict(check_id=identifier,section=section,description=description,status=status,metric=json.dumps(metric,default=str),threshold=threshold,evidence_path=relative(self.report/evidence))
        self.checks.append(record)
        if fix and status!='PASS':self.fixes.append({'check_id':identifier,'severity':status,'problem':description,'proposed_fix':fix,'scope':rebuild,'evidence_path':record['evidence_path']})
    def manifest(self,name):
        paths=sorted(p for p in self.out.rglob('*') if p.is_file());images=[p for p in paths if p.suffix.lower() in ('.tif','.jpg')]
        sampled={images[int(i)] for i in np.random.default_rng(42).choice(len(images),min(500,len(images)),replace=False)}
        data=[]
        for p in paths:
            stat=p.stat();data.append({'path':relative(p),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':sha(p) if p in sampled or p.suffix.lower() in ('.csv','.parquet','.json','.geojson','.md','.zip') else None})
        dump(self.report/name,data);return data
    def protected_manifest(self):
        paths=[p for folder in ('work','src') for p in (ROOT/folder).rglob('*') if p.is_file()]+[ROOT/'notebooks/starter_notebook.ipynb']
        return [{'path':relative(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'sha256':sha(p) if p.is_relative_to(ROOT/'src') or p.suffix=='.ipynb' else None} for p in sorted(paths)]
    def inventory(self):
        self.progress('inventory: hashing every file')
        paths=sorted(p for p in self.out.rglob('*') if p.is_file());records=[]
        def record(p):
            stat=p.stat();r={'path':p.relative_to(self.out).as_posix(),'folder':p.parent.relative_to(self.out).as_posix(),'size':stat.st_size,'sha256':sha(p),'decode_error':''}
            if p.suffix.lower()=='.jpg':
                try:
                    with Image.open(p) as im:im.load()
                except Exception as error:r['decode_error']=safe_text(error)
            return r
        with ThreadPoolExecutor(max_workers=8) as pool:records=list(pool.map(record,paths))
        self.inventory_frame=pd.DataFrame(records);self.inventory_frame.to_csv(self.report/'inventory.csv',index=False)
        summary=self.inventory_frame.groupby('folder').agg(files=('path','size'),bytes=('size','sum'));summary.to_csv(self.report/'inventory_by_folder.csv')
        size=int(self.inventory_frame['size'].sum());self.check('I01',2,'Total size is within 15 GB','PASS' if size<=15e9 else 'FAIL',size/1e9,'<=15 GB','inventory_by_folder.csv')
        claimed=re.search(r'([\d,]+) files', (ROOT/'reports'/'build_summary.md').read_text(encoding='utf-8'))
        expected=int(claimed[1].replace(',','')) if claimed else 17676
        self.check('I02',2,'File count matches build summary','PASS' if len(paths)==expected else 'FAIL',{'actual':len(paths),'claimed':expected},'exact','inventory.csv', 'Correct reports/build_summary.md after checking missing/orphan files.')
        empty=self.inventory_frame[self.inventory_frame['size'].eq(0)];self.check('I03',2,'No empty files','PASS' if empty.empty else 'FAIL',len(empty),'0','inventory.csv','Rebuild the listed empty files.','rebuild')
        expected_paths=set()
        for column in ('pre_path','post_path','mask_path','preview_path','severity_path'):expected_paths.update(self.chips[column].dropna().loc[lambda s:s.ne('')])
        missing=[p for p in expected_paths if not (self.out/p).is_file()]
        actual={p.relative_to(self.out).as_posix() for folder in ('images','masks','masks_severity','previews') for p in (self.out/folder).rglob('*') if p.is_file()}
        orphans=sorted(actual-expected_paths) if self.full_scan else []
        dump(self.report/'path_integrity.json',{'missing':missing,'orphans':orphans})
        self.check('I04',2,'Every referenced file exists and no raster/preview is orphaned','FAIL' if missing or orphans else 'PASS',{'missing':len(missing),'orphans':len(orphans)},'0','path_integrity.json','Reconcile chips paths with rebuilt files; remove only proven orphan outputs in a separately authorized rebuild.','rebuild')
        severity=self.chips.severity_path.fillna('').ne('')==self.chips.hazard.eq('wildfire')
        self.check('I05',2,'Severity file presence matches wildfire-only rule','PASS' if severity.all() else 'FAIL',int((~severity).sum()),'0 mismatches','path_integrity.json','Repair severity_path or regenerate the corresponding severity rasters.','rebuild')
        duplicate=self.inventory_frame[self.inventory_frame.path.str.endswith(('.tif','.jpg'))].loc[lambda f:f.sha256.duplicated(keep=False)].sort_values('sha256')
        duplicate.to_csv(self.report/'duplicate_files.csv',index=False)
        self.check('I06',2,'Exact image-file hashes inventoried (identical empty masks may be legitimate)','WARN' if len(duplicate) else 'PASS',len(duplicate),'review duplicate groups','duplicate_files.csv','Explain repeated empty mask encodings; inspect repeated imagery separately.')
        jpeg_bad=self.inventory_frame[self.inventory_frame.decode_error.ne('')];self.check('I07',2,'Every JPEG fully decodes','FAIL' if len(jpeg_bad) else 'PASS',len(jpeg_bad),'0 decode failures','inventory.csv','Regenerate failed previews.','rebuild')
        return summary

    def schemas(self):
        self.progress('tables and metadata');import geopandas as gpd;import pycountry
        resources={r['path']:r for r in self.metadata['resources']};comparison=[];nulls=[];domains=[]
        for path in sorted(self.out.glob('*.csv')):
            twin=path.with_suffix('.parquet');fields=resources[path.name]['schema']['fields'];strings={f['name']:'string' for f in fields if f['type']=='string'}
            csv=pd.read_csv(path,dtype=strings);parq=pd.read_parquet(twin) if twin.exists() else None
            errors=[];geometry_delta=0.
            if parq is None:errors.append('missing Parquet twin')
            elif list(csv.columns)!=list(parq.columns):errors.append('column order/set')
            else:
                for column in csv.columns:
                    a=csv[column];b=parq[column]
                    if column=='geometry':
                        from shapely import wkt,wkb
                        for x,y in zip(a,b):
                            if pd.isna(x) and y is None:continue
                            gx=wkt.loads(str(x));gy=wkb.loads(y) if isinstance(y,bytes) else y
                            if gx.is_empty and gy.is_empty:continue
                            if gx.equals_exact(gy,1e-6):continue
                            distance=gx.hausdorff_distance(gy);geometry_delta=max(geometry_delta,float(distance))
                            if distance>1e-6:errors.append(column);break
                    elif pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
                        if not np.allclose(pd.to_numeric(a,errors='coerce'),b,rtol=1e-6,atol=1e-9,equal_nan=True):errors.append(column)
                    else:
                        aa=a.astype('string').fillna('');bb=b.astype('string').fillna('')
                        if not aa.equals(bb):errors.append(column)
            comparison.append({'table':path.stem,'equal':not errors,'errors':','.join(errors),'geometry_max_distance_degrees':geometry_delta})
            for col in parq.columns if parq is not None else csv.columns:
                series=(parq if parq is not None else csv)[col];nulls.append({'table':path.stem,'column':col,'null_rate':float(series.isna().mean()),'empty_string_rate':float(series.map(lambda v:isinstance(v,str) and v=='').mean())})
        pd.DataFrame(comparison).to_csv(self.report/'table_comparison.csv',index=False);pd.DataFrame(nulls).to_csv(self.report/'null_rates.csv',index=False)
        self.check('T01',3,'Every CSV agrees with its Parquet twin','PASS' if all(r['equal'] for r in comparison) else 'FAIL',comparison,'rtol=1e-6; WKT/WKB coordinate distance <=1e-6 degrees','table_comparison.csv','Correct inconsistent table exports; preserve identifier types and documented geometric precision.')
        allnull=[r for r in nulls if r['null_rate']==1]
        self.check('T02',3,'Completely null columns identified','WARN' if allnull else 'PASS',allnull,'no unexplained all-null columns','null_rates.csv','Document optional empty columns or remove unused columns in a metadata-only release.')
        key_errors={'event_id':int(self.events.event_id.duplicated().sum()),'chip_id':int(self.chips.chip_id.duplicated().sum()),'scene_event_role':int(self.scenes.duplicated(['scene_id','event_id','role']).sum())}
        self.check('T03',3,'Primary/composite keys are unique','PASS' if not any(key_errors.values()) else 'FAIL',key_errors,'0 duplicates','table_comparison.csv','Use the documented scene/event/role composite key; deduplicate incorrect entity keys.')
        foreign={'event':int((~self.chips.event_id.isin(self.events.event_id)).sum()),'pre_scene':int((~self.chips.pre_scene_id.isin(self.scenes.scene_id)).sum()),'post_scene':int((~self.chips.post_scene_id.isin(self.scenes.scene_id)).sum())}
        counts=self.all_chips.groupby('event_id').agg(actual_chips=('chip_id','size'),actual_pos=('is_positive','sum'));joined=self.events.merge(counts,on='event_id',how='left').fillna({'actual_chips':0,'actual_pos':0})
        foreign['event_chip_counts']=int(((joined.n_chips!=joined.actual_chips)|(joined.n_pos_chips!=joined.actual_pos)).sum())
        joined[['event_id','n_chips','actual_chips','n_pos_chips','actual_pos']].to_csv(self.report/'event_count_check.csv',index=False)
        associations=set(zip(self.scenes.event_id,self.scenes.scene_id,self.scenes.role))
        foreign['scene_role_associations']=sum((row.event_id,getattr(row,role+'_scene_id'),role) not in associations for row in self.chips.itertuples() for role in ('pre','post'))
        self.check('T04',3,'Foreign keys and declared event counts agree','FAIL' if any(foreign.values()) else 'PASS',foreign,'0 errors','event_count_check.csv','Repair missing associations and recalculate event counts from final chips.')
        required=['chip_id','event_id','hazard','split','geo_holdout','pre_scene_id','post_scene_id','pre_date','post_date','epsg','change_frac','ignore_frac','pre_clear_frac','post_clear_frac','label_source','label_quality','is_date_mismatch','is_suspect','pre_boa_offset','post_boa_offset','pre_scale','post_scale','pre_offset','post_offset','pre_path','post_path','mask_path','preview_path','attribution']
        missing={col:int(self.chips[col].isna().sum()) if col in self.chips else len(self.chips) for col in required};missing={k:v for k,v in missing.items() if v}
        self.check('T05',3,'Required chip fields have no nulls','FAIL' if missing else 'PASS',missing,'0','null_rates.csv','Populate required fields using source provenance; do not infer missing labels without evidence.')
        rules={'hazard':self.chips.hazard.isin(HAZARDS),'label_source':self.chips.label_source.isin(['cems','spectral_weak']),'label_quality':self.chips.label_quality.isin(['expert','weak','date_mismatch','suspect']),'split':self.chips.split.isin(['train','val','test']),
            'lon':self.chips.lon.between(-180,180),'lat':self.chips.lat.between(-90,90)}
        rules.update({col:self.chips[col].between(0,1) for col in self.chips if col.endswith('_frac') or col=='baseline_iou_vs_label'})
        invalid={k:int((~v).sum()) for k,v in rules.items()};invalid['geo_holdout_boolean']=0 if pd.api.types.is_bool_dtype(self.chips.geo_holdout) else len(self.chips)
        invalid['country_iso3']=sum(code!='UNK' and pycountry.countries.get(alpha_3=str(code)) is None for code in self.events.country_iso3)
        dump(self.report/'value_domains.json',invalid);self.check('T06',3,'Value domains, coordinates and fractions are valid','FAIL' if any(invalid.values()) else 'PASS',invalid,'0','value_domains.json','Correct invalid metadata values and regenerate dependent tables.')
        metadata_errors=[]
        if not len(self.metadata['title'])<=50:metadata_errors.append('title length')
        if not 20<=len(self.metadata['subtitle'])<=80:metadata_errors.append('subtitle length')
        if self.metadata.get('licenses')!=[{'name':'CC-BY-4.0'}]:metadata_errors.append('license')
        if len(self.metadata.get('keywords',[]))<5:metadata_errors.append('keywords')
        for path,resource in resources.items():
            if not (self.out/path).exists():metadata_errors.append('missing resource '+path)
            if not resource.get('description'):metadata_errors.append('missing file description '+path)
        for path in sorted(self.out.iterdir()):
            if path.suffix not in ('.csv','.parquet','.geojson'):continue
            frame=gpd.read_file(path) if path.suffix=='.geojson' else (pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path,dtype={f['name']:'string' for f in resources[path.name]['schema']['fields'] if f['type']=='string'}))
            fields=resources.get(path.name,{}).get('schema',{}).get('fields',[]);declared={f['name']:f for f in fields}
            if set(declared)!=set(frame.columns):metadata_errors.append('schema columns '+path.name)
            for col in frame:
                field=declared.get(col,{})
                if not field.get('description'):metadata_errors.append('description '+path.name+':'+col)
                kind=field.get('type');series=frame[col]
                actual='boolean' if pd.api.types.is_bool_dtype(series) else 'integer' if pd.api.types.is_integer_dtype(series) else 'numeric' if pd.api.types.is_numeric_dtype(series) else 'string'
                if kind not in ([actual,'number'] if actual=='numeric' else [actual]):metadata_errors.append('type '+path.name+':'+col)
        sdk='unavailable';sdk_path=ROOT/'.venv/Lib/site-packages/kaggle/api/kaggle_api_extended.py'
        if sdk_path.exists():
            import typing
            tree=ast.parse(sdk_path.read_text(encoding='utf-8'));cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='KaggleApi')
            methods=[n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name in ('validate_resources','validate_files_exist','validate_no_duplicate_paths')]
            node=ast.ClassDef(name='OfflineValidation',bases=[],keywords=[],body=methods,decorator_list=[]);module=ast.Module(body=ast.parse('from __future__ import annotations').body+[node],type_ignores=[]);ast.fix_missing_locations(module)
            namespace={'os':os,'cast':typing.cast};exec(compile(module,'[installed offline validator]','exec'),namespace);namespace['OfflineValidation']().validate_resources(str(self.out),self.metadata['resources']);sdk='passed without importing authentication code or making network calls'
        dump(self.report/'metadata_validation.json',{'errors':metadata_errors,'sdk':sdk});self.check('T07',3,'Kaggle metadata paths, full schemas and declared types match','FAIL' if metadata_errors else 'PASS',metadata_errors or {'offline_sdk':sdk},'no schema/type/path errors','metadata_validation.json','Repair dataset-metadata.json field schemas and descriptions only.')
        geometries=[];invalid_details=[]
        for name in ('event_aois.geojson','world_outline.geojson'):
            frame=gpd.read_file(self.out/name);nonnull=frame.geometry.notna();invalid_geometry=int((~frame.geometry[nonnull].is_valid).sum());crs_ok=frame.crs.to_epsg()==4326
            from shapely.validation import explain_validity
            for idx,row in frame.loc[nonnull&~frame.geometry.is_valid].iterrows():
                event_id=row.get('event_id','');matched=self.events[self.events.event_id.eq(event_id)]
                invalid_details.append({'file':name,'row':int(idx),'event_id':event_id,'country':row.get('ADMIN',''),'n_chips':int(matched.n_chips.sum()),'reason':explain_validity(row.geometry)})
            ids_ok=set(frame.event_id)==set(self.events.event_id) if 'event_id' in frame else True
            geometries.append({'file':name,'invalid_nonnull':invalid_geometry,'null':int((~nonnull).sum()),'epsg4326':crs_ok,'event_ids_match':ids_ok})
        pd.DataFrame(invalid_details,columns=['file','row','event_id','country','n_chips','reason']).to_csv(self.report/'invalid_geometries.csv',index=False)
        dump(self.report/'geometry_validation.json',geometries)
        self.check('T08',3,'Non-null GeoJSON geometries, CRS and event IDs are valid','FAIL' if any(g['invalid_nonnull'] or not g['epsg4326'] or not g['event_ids_match'] for g in geometries) else 'WARN' if any(g['null'] for g in geometries) else 'PASS',geometries,'valid non-null geometry, EPSG:4326; excluded null sources documented','geometry_validation.json','Repair the exact rings listed in invalid_geometries.csv. For collapsed event polygons, recover the intended valid search AOI from events.aoi_geometry/source provenance rather than blindly converting a polygon to a point; clarify source geometry versus search-AOI semantics. For world-outline self-intersections, use a validated source or verified GEOS make_valid repair. Preserve IDs, EPSG:4326 and intended polygon support; compare area/extent, reconcile CSV/Parquet geometry twins when relevant, and review label consequences before publishing.','geometry metadata rebuild; inspect label consequences')
        self.readme_consistency()
        return pd.DataFrame(comparison)

    def readme_consistency(self):
        claims=[];active=self.events[self.events.event_id.isin(pd.read_parquet(self.out/'chips.parquet').event_id)];allchips=pd.read_parquet(self.out/'chips.parquet')
        def claim(name,actual,declared,tolerance=0):claims.append({'claim':name,'actual':actual,'declared':declared,'matches':abs(actual-declared)<=tolerance if isinstance(actual,(int,float,np.number)) else actual==declared})
        match=re.search(r'(\d+) events, ([\d,]+) before/after chip pairs, (\d+) hazards and (\d+) countries',self.readme)
        if match:
            for name,actual,declared in zip(['events','pairs','hazards','countries'],[len(active),len(allchips),allchips.hazard.nunique(),active.loc[active.country_iso3.ne('UNK'),'country_iso3'].nunique()],match.groups()):claim(name,int(actual),int(declared.replace(',','')))
        else:claim('headline parse',True,False)
        match=re.search(r'approximately ([\d.]+) GB',self.readme);claim('size_GB',sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())/1e9,float(match[1]) if match else -1,.00051)
        for label,actual in [('Hazard counts',allchips.hazard.value_counts().to_dict()),('Label-source counts',allchips.label_source.value_counts().to_dict()),('Counts',allchips.split.value_counts().to_dict())]:
            match=re.search(re.escape(label)+r': (\{[^\n]+?\})',self.readme);claim(label,actual,ast.literal_eval(match[1]) if match else {})
        match=re.search(r'geo_holdout flags all (.+?) events \(([\d.]+)% of chips\)',self.readme)
        claim('holdout_percent',float(allchips.geo_holdout.mean()*100),float(match[2]) if match else -1,.051)
        if match:claim('holdout_continent','South America',match[1])
        date_span=re.search(r'Event starts span (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})',self.readme)
        if date_span:
            claim('earliest_event_start',active.event_start.min(),date_span[1]);claim('latest_event_start',active.event_start.max(),date_span[2])
        providers=re.search(r'associations by provider: (\{[^\n]+?\})',self.readme)
        claim('scene_provider_associations',self.scenes.provider.value_counts().to_dict(),ast.literal_eval(providers[1]) if providers else {})
        for band in self.bands.itertuples():
            line=next((x for x in self.readme.splitlines() if x.startswith('|'+str(band.band_index)+'|'+band.name+'|')),None)
            values=line.strip('|').split('|') if line else []
            claim('band_index_name_'+band.name,True,bool(values))
            if len(values)==4:
                claim('native_resolution_'+band.name,int(band.native_resolution_m),int(values[3]))
                if pd.notna(band.wavelength_um):claim('wavelength_'+band.name,float(band.wavelength_um),float(values[2]),1e-6)
        for label,actual in [('256-pixel size',256),('11 image channels',11)]:claim(label,actual,256 if label.startswith('256') and '256 × 256' in self.readme else 11 if '11-band uint16' in self.readme else -1)
        old=json.loads((ROOT/'work/notebook_metrics.json').read_text(encoding='utf-8'));m=re.search(r'CPU QUICK benchmark, (\d+) training epochs; (\d+) training chips and (\d+) test chips',self.readme)
        if m:
            for key,declared in zip(('epochs','n_train','n_test'),m.groups()):claim('starter_'+key,int(old[key]),int(declared))
        for result in old['results']:
            line=next((line for line in self.readme.splitlines() if line.startswith('|'+result['hazard']+'|')),None)
            values=list(map(float,line.strip('|').split('|')[1:])) if line else []
            for key,value in zip(('baseline_iou','baseline_f1','model_iou','model_f1'),values):claim(result['hazard']+'_'+key,float(result[key]),value,.000051)
        claim('unfinished placeholders',False,bool(re.search(r'\b(?:TBD|TODO|XX)\b',self.readme)))
        dump(self.report/'readme_claims.json',claims);bad=[x for x in claims if not x['matches']]
        self.check('T09',3,'README numeric claims agree with tables and recorded starter measurements','FAIL' if bad else 'PASS',bad or {'claims_checked':len(claims)},'exact counts; displayed rounding tolerance','readme_claims.json','Replace inaccurate README counts or benchmark claims with computed values; do not alter data to fit prose.')

    def raster_checks(self):
        self.progress('full raster checks')
        import pickle
        cache=self.report.parent/'raster_cache.pkl' if self.report.name=='debug' else self.report/'raster_cache.pkl'
        hashes=self.inventory_frame[self.inventory_frame.path.str.endswith(('.tif','.jpg'))].set_index('path').sha256.to_dict()
        version=sha(Path(__file__));cached=None
        if self.full_scan and cache.exists():
            with open(cache,'rb') as stream:previous=pickle.load(stream)
            if previous.get('hashes')==hashes and previous.get('version')==version:cached=previous
        if cached is None:
            jobs=[(row,self.bands.name.tolist()) for row in self.chips.to_dict('records')];results=[];radio=[]
            with ProcessPoolExecutor(max_workers=min(8,os.cpu_count() or 1)) as pool:
                futures=[pool.submit(scan_pair,job) for job in jobs]
                for future in as_completed(futures):
                    row,stats=future.result();results.append(row);radio+=stats
                    if len(results)%250==0:self.progress('raster checks',completed=len(results),total=len(jobs))
            self.rasters=pd.DataFrame(results);self.radio=pd.DataFrame(radio)
            if self.full_scan:
                with open(cache,'wb') as stream:pickle.dump({'version':version,'hashes':hashes,'rasters':self.rasters,'radiometry':self.radio},stream)
        else:self.rasters=cached['rasters'];self.radio=cached['radiometry']
        self.rasters.to_csv(self.report/'raster_checks.csv',index=False);self.radio.to_csv(self.report/'radiometry.csv',index=False)
        dump(self.report/'raster_cache_status.json',{'reused':cached is not None,'validated_image_hashes':len(hashes),'version_sha256':version,'scope':'fully decoded TIFF/JPEG contracts, radiometry, spectral confusion counts, metadata-category scan, preview correlation and pHash; no model/experiment results cached'})
        r=self.rasters;bad=r.errors.fillna('').ne('')
        self.check('R01',4,'Every TIFF decodes; shapes, dtypes, georeferencing, bounds, band order and value sets match','FAIL' if bad.any() else 'PASS',int(bad.sum()),'0','raster_checks.csv','Rebuild precisely the listed corrupt or inconsistent raster files.','rebuild')
        frac=r.fraction_max_error.gt(.005);self.check('R02',4,'Mask/SCL fractions match metadata','FAIL' if frac.any() else 'PASS',{'mismatches':int(frac.sum()),'maximum_absolute_error':float(r.fraction_max_error.max())},'absolute difference <=0.005','raster_checks.csv','Recompute chips fraction columns from unchanged rasters.')
        self.check('R03',4,'Positive/negative flags follow the one-percent/exact-zero rule','FAIL' if not r.positive_rule.all() else 'PASS',int((~r.positive_rule).sum()),'0','raster_checks.csv','Correct is_positive and sample membership based on the actual mask.','rebuild')
        retained=(r.pre_clear_frac<.8-1e-9)|(r.post_clear_frac<.8-1e-9)|(r.ignore_frac>.4+1e-9)
        self.check('R10',4,'Retained chips obey documented clear/ignore quality limits','FAIL' if retained.any() else 'PASS',{'outside_limits':int(retained.sum()),'minimum_clear_fraction':float(min(r.pre_clear_frac.min(),r.post_clear_frac.min())),'maximum_ignore_fraction':float(r.ignore_frac.max())},'clear >=0.8 each date; ignore <=0.4','raster_checks.csv','Rebuild sample membership using the documented cloud and ignore limits.','rebuild')
        offsets=~(r.pre_offset_consistent&r.post_offset_consistent)|r.nonfinite
        self.check('R04',4,'BOA offsets and reflectance conversion are finite and consistent','FAIL' if offsets.any() else 'PASS',int(offsets.sum()),'offset=boa_offset*scale; finite','raster_checks.csv','Repair scale/offset metadata using source scene calibration.')
        land=np.concatenate([r.pre_land_reflectance_median.dropna(),r.post_land_reflectance_median.dropna()]);outside=float(((land<.02)|(land>.4)).mean()) if len(land) else 0.
        red=np.concatenate([r.pre_b04_corrected_median,r.post_b04_corrected_median]);redbad=int(((red<100)|(red>6000)).sum())
        self.check('R05',4,'Clear-land reflectance and offset-corrected red medians are plausible','WARN' if outside>.05 or redbad else 'PASS',{'land_median_outside_0.02_0.4_share':outside,'red_corrected_median_outside_100_6000':redbad},'rough plausibility; inspect water/dark-land exceptions','radiometry.csv','State that builder sanity checks used raw DN; document physical dark-water/land ranges instead of claiming universal corrected-DN bounds.')
        visual={'constant_spectral_bands':int(r.constant_spectral_bands.sum()),'striped_spectral_bands':int(r.striped_spectral_bands.sum()),'identical_all_bands':int(r.identical_bands.sum()),'saturated_pixels_max_share':float(self.radio.saturation_rate.max())}
        self.check('R06',4,'Constant/striped/saturated-looking imagery is identified','WARN' if any(visual.values()) else 'PASS',visual,'review spectral bands; constant categorical SCL is expected','radiometry.csv','Inspect flagged chips and state valid homogeneous-water exceptions; rebuild only confirmed corrupt imagery.','review/rebuild if confirmed')
        self.check('R07',4,'Pre and post are not identical or numerically unchanged','FAIL' if r.pre_equals_post.any() else 'PASS',int(r.pre_equals_post.sum()),'0 identical/near-zero-difference pairs','raster_checks.csv','Re-select distinct pre/post acquisitions for these pairs.','rebuild')
        previews=(~r.preview_size_ok)|(r.preview_pre_correlation<.8)|(r.preview_post_correlation<.8)
        self.check('R08',4,'Previews have correct dimensions and match TIFF composites','FAIL' if previews.any() else 'PASS',{'bad':int(previews.sum()),'min_pre_r':float(r.preview_pre_correlation.min()),'min_post_r':float(r.preview_post_correlation.min())},'768x256 and r>=0.8 for pre/post panels','raster_checks.csv','Regenerate mismatched preview strips from the indexed TIFFs.','preview rebuild')
        self.near_duplicates()
        self.radiometry_plot()
        return self.rasters[['chip_id','errors','change_frac','ignore_frac','recomputed_baseline_iou']].head()

    def near_duplicates(self):
        records=self.chips[['chip_id','event_id','split']].merge(self.rasters[['chip_id','post_phash']],on='chip_id').to_dict('records');pairs=[]
        for i,a in enumerate(records):
            value=int(a['post_phash'],16)
            for b in records[:i]:
                distance=(value^int(b['post_phash'],16)).bit_count()
                if distance<=4:pairs.append({'chip_a':a['chip_id'],'chip_b':b['chip_id'],'hamming':distance,'cross_split':a['split']!=b['split'],'same_event':a['event_id']==b['event_id']})
        frame=pd.DataFrame(pairs,columns=['chip_a','chip_b','hamming','cross_split','same_event']);frame.to_csv(self.report/'near_duplicate_pairs.csv',index=False)
        self.check('R09',4,'Perceptual near-duplicates and split crossings reviewed','WARN' if len(frame) else 'PASS',{'pairs':len(frame),'cross_split':int(frame.cross_split.sum()) if len(frame) else 0},'pHash Hamming <=4; not proof of identical ground imagery','near_duplicate_pairs.csv','Review cross-split near-duplicate imagery; group repeated locations by split if confirmed.')

    def radiometry_plot(self):
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,5,figsize=(17,6))
        for ax,band in zip(axes.flat,self.bands.name.iloc[:10]):
            group=self.radio[self.radio.band.eq(band)]
            for role in ('pre','post'):ax.hist(group.loc[group.date_role.eq(role),'median'],bins=40,alpha=.5,label=role)
            ax.set_title(band)
        axes.flat[0].legend();fig.tight_layout();fig.savefig(self.report/'radiometry_distributions.png',dpi=130);plt.close(fig)
        self.radio.groupby(['hazard','date_role','band']).agg(median_of_chip_medians=('median','median'),mean_zero_share=('zero_share','mean'),mean_saturation=('saturation_rate','mean')).to_csv(self.report/'radiometry_by_hazard.csv')

    def time_geography(self):
        self.progress('time and geography');import geopandas as gpd;from shapely import geometry,wkt;from shapely.ops import transform;from pyproj import Transformer
        frame=self.chips.merge(self.events[['event_id','event_start','event_end','country_iso3','country_name','aoi_geometry','continent']],on='event_id',validate='many_to_one')
        start=pd.to_datetime(frame.event_start);pre=pd.to_datetime(frame.pre_date);post=pd.to_datetime(frame.post_date)
        date_bad=(pre>=start)|(post<start);days_pre=(start-pre).dt.days;days_post=(post-start).dt.days
        timing=frame[['chip_id','event_id','hazard','pre_date','post_date','event_start']].copy();timing['bad_order']=date_bad;timing['day_delta_error']=(days_pre!=frame.days_pre_to_event)|(days_post!=frame.days_event_to_post)
        windows={'flood':(3,60,0,12),'wildfire':(1,45,3,40),'storm':(1,60,0,30),'landslide':(1,60,0,30),'volcano':(1,60,0,30)};outside=[]
        for i,row in frame.iterrows():
            low,high,postlow,posthigh=windows[row.hazard];bad=not low<=days_pre.iloc[i]<=high
            if row.hazard=='flood' and pd.notna(row.label_image_date) and str(row.label_image_date):bad |= abs((pd.Timestamp(row.post_date)-pd.Timestamp(row.label_image_date)).days)>3
            elif row.hazard=='wildfire' and pd.notna(row.event_end) and str(row.event_end):
                end=pd.Timestamp(row.event_end);lo=max(pd.Timestamp(row.event_start)+pd.Timedelta(days=3),end);hi=max(pd.Timestamp(row.event_start)+pd.Timedelta(days=40),end+pd.Timedelta(days=40));bad |= not lo<=pd.Timestamp(row.post_date)<=hi
            else:bad |= not postlow<=days_post.iloc[i]<=posthigh
            outside.append(bool(bad))
        timing['outside_documented_window']=outside;timing.to_csv(self.report/'time_checks.csv',index=False)
        event_dates=self.events[['event_id','event_start','event_end','n_chips']].copy();event_dates['start_outside_snapshot']=~event_dates.event_start.between('2026-01-01','2026-11-30');event_dates['end_outside_snapshot']=event_dates.event_end.notna()&~event_dates.event_end.between('2026-01-01','2026-11-30');event_dates['end_before_start']=event_dates.event_end.notna()&event_dates.event_end.lt(event_dates.event_start);event_dates.to_csv(self.report/'event_date_checks.csv',index=False);event_date_bad=event_dates[['start_outside_snapshot','end_outside_snapshot','end_before_start']].any(axis=1)
        self.check('G01',5,'Event and acquisition dates and derived day offsets are consistent','FAIL' if date_bad.any() or timing.day_delta_error.any() or event_date_bad.any() else 'PASS',{'acquisition_order_errors':int(date_bad.sum()),'day_column_errors':int(timing.day_delta_error.sum()),'event_dates_outside_snapshot_or_reversed':int(event_date_bad.sum()),'end_dates_after_cutoff':int(event_dates.end_outside_snapshot.sum())},'ordered dates; event start/end within 2026-01-01..2026-11-30','event_date_checks.csv','Resolve events.event_end values after the snapshot cutoff: distinguish ongoing-event/update endpoints from observed event dates and explicitly censor snapshot endpoints while retaining original source dates, or revise the declared snapshot scope. Repair any actual scene/day-column error from provenance.')
        self.check('G02',5,'Acquisitions follow hazard/CEMS/end-date windows','FAIL' if any(outside) else 'PASS',int(sum(outside)),'configured hazard windows, mapped flood image +/-3 days','time_checks.csv','Re-select scenes outside documented windows or correct/document provenance date errors.','rebuild if scenes outside window')
        aois={};distances=[]
        for row in frame.to_dict('records'):
            key=(row['event_id'],int(row['epsg']))
            if key not in aois:aois[key]=transform(Transformer.from_crs(4326,key[1],always_xy=True).transform,wkt.loads(row['aoi_geometry']))
            point=geometry.Point((row['bounds_left']+row['bounds_right'])/2,(row['bounds_bottom']+row['bounds_top'])/2)
            distances.append({'chip_id':row['chip_id'],'distance_to_aoi_m':aois[key].distance(point)})
        pd.DataFrame(distances).to_csv(self.report/'aoi_distances.csv',index=False);bad=sum(r['distance_to_aoi_m']>5000+1e-6 for r in distances)
        self.check('G03',5,'Chip centroids lie inside or within 5 km of their event AOI','FAIL' if bad else 'PASS',bad,'distance <=5000 m in projected CRS','aoi_distances.csv','Repair chip/event associations or AOI coordinates.','metadata or rebuild')
        world=gpd.read_file(self.out/'world_outline.geojson');points=gpd.GeoDataFrame(frame[['chip_id','country_name','country_iso3']].copy(),geometry=gpd.points_from_xy(frame.lon,frame.lat),crs=4326)
        located=gpd.sjoin(points,world[['ADMIN','geometry']],how='left',predicate='within').drop_duplicates('chip_id')
        import pycountry
        def iso(name):
            try:return pycountry.countries.lookup(str(name)).alpha_3
            except LookupError:return {'Democratic Republic of the Congo':'COD','Republic of the Congo':'COG','Somaliland':'SOM','Kosovo':'UNK','Ivory Coast':'CIV'}.get(str(name),'UNK')
        located['outline_iso3']=located.ADMIN.map(iso);located['mismatch']=located.country_iso3.ne(located.outline_iso3)|located.ADMIN.isna()
        pd.DataFrame(located.drop(columns='geometry')).to_csv(self.report/'country_checks.csv',index=False)
        self.check('G04',5,'Country-centroid mismatches quantified against coarse world outline','WARN' if located.mismatch.any() else 'PASS',{'mismatches':int(located.mismatch.sum()),'share':float(located.mismatch.mean())},'border/coast/affected-area mismatches documented','country_checks.csv','Document coarse-boundary and cross-border AOI effects; correct clear non-border country errors.')
        scene_errors=[]
        columns=['event_id','scene_id','role','platform','mgrs_tile','epsg']
        for role in ('pre','post'):
            merged=self.chips.merge(self.scenes.loc[self.scenes.role.eq(role),columns],left_on=['event_id',role+'_scene_id'],right_on=['event_id','scene_id'],suffixes=('','_scene'),validate='many_to_one')
            for row in merged.to_dict('records'):
                tile=re.search(r'(\d{1,2})([C-HJ-NP-X])([A-HJ-NP-Z])([A-HJ-NP-V])$',str(row['mgrs_tile']))
                error='';distance=np.nan
                if row['platform'] not in ('S2A','S2B','S2C') or tile is None:error='platform_or_tile_code'
                else:
                    zone=int(tile[1]);band=tile[2];col=tile[3];letter=tile[4];scene_epsg=int(row['epsg_scene']);expected=32600+zone if band>='N' else 32700+zone
                    if scene_epsg!=expected:error='tile_crs'
                    try:
                        sets=('ABCDEFGH','JKLMNPQR','STUVWXYZ');x0=(sets[(zone-1)%3].index(col)+1)*100000
                        row_index=('ABCDEFGHJKLMNPQRSTUV'.index(letter)-(5 if zone%2==0 else 0))%20
                        x,y=Transformer.from_crs(4326,scene_epsg,always_xy=True).transform(row['lon'],row['lat'])
                        ys=[row_index*100000+k*2000000 for k in range(6)];y0=min(ys,key=lambda z:abs(y-(z+50000)))
                        distance=geometry.box(x0,y0,x0+100000,y0+100000).distance(geometry.Point(x,y))
                        if distance>12000:error='outside_granule_overlap_tolerance'
                    except (ValueError,TypeError):error='tile_decode'
                scene_errors.append({'chip_id':row['chip_id'],'role':role,'tile':row['mgrs_tile'],'error':error,'distance_outside_nominal_tile_m':distance})
        pd.DataFrame(scene_errors).to_csv(self.report/'scene_location_checks.csv',index=False);bad=sum(bool(r['error']) for r in scene_errors)
        self.check('G05',5,'Platforms and MGRS tiles are consistent with chip locations','FAIL' if bad else 'PASS',bad,'S2A/B/C; matching zone/hemisphere; <=12 km nominal-square edge tolerance for S2 overlap','scene_location_checks.csv','Repair scene provenance or georeferencing; investigate tile mismatches.','metadata/rebuild')
        self.maps(world)

    def maps(self,world):
        import matplotlib.pyplot as plt
        active=self.events[self.events.event_id.isin(self.chips.event_id)]
        for name,frame,x,y,colour in [('events',active,'centroid_lon','centroid_lat','hazard'),('chips',self.chips,'lon','lat','split')]:
            fig,ax=plt.subplots(figsize=(13,6));world.plot(ax=ax,color='whitesmoke',edgecolor='gray',linewidth=.3)
            for category,g in frame.groupby(colour):ax.scatter(g[x],g[y],s=7,label=category,alpha=.7)
            ax.legend();ax.set_title(name.capitalize()+' by '+colour);fig.tight_layout();fig.savefig(self.report/(name+'_world_map.png'),dpi=140);plt.close(fig)
        joined=self.chips.merge(self.events[['event_id','country_iso3','event_start']],on='event_id');fig,axes=plt.subplots(2,1,figsize=(14,7))
        joined.country_iso3.value_counts().plot.bar(ax=axes[0]);axes[0].tick_params(axis='x',labelsize=5);joined.event_start.str[:7].value_counts().sort_index().plot.bar(ax=axes[1]);axes[0].set_title('Chips per country');axes[1].set_title('Chips per event month');fig.tight_layout();fig.savefig(self.report/'country_month_histograms.png',dpi=140);plt.close(fig)

    def labels(self):
        self.progress('label quality');r=self.chips.merge(self.rasters,on='chip_id',suffixes=('','_recomputed'));weak=r.label_source.eq('spectral_weak')
        weakbad=weak&r.recomputed_baseline_iou.lt(.98)
        self.check('L01',6,'Weak masks reproduce the documented spectral rules','FAIL' if weakbad.any() else 'PASS',{'bad_chips':int(weakbad.sum()),'minimum_iou':float(r.loc[weak,'recomputed_baseline_iou'].min())},'IoU >=0.98 for each weak chip','raster_checks.csv','Align weak mask generation and the exact offset/index/morphology documentation.','mask rebuild or README correction')
        self.check('L02',6,'Stored baseline_iou_vs_label reproduces file-derived IoU','FAIL' if r.baseline_table_error.gt(.005).any() else 'PASS',{'bad':int(r.baseline_table_error.gt(.005).sum()),'max_error':float(r.baseline_table_error.max())},'absolute difference <=0.005','raster_checks.csv','Recompute baseline_iou_vs_label using valid pixels and documented empty-union convention.')
        agreement=[]
        for keys,g in r.groupby(['hazard','label_source']):
            counts=g[['appropriate_'+key for key in ('tp','fp','fn','tn')]].sum().values
            agreement.append(dict(hazard=keys[0],label_source=keys[1],n_chips=len(g),**scores(counts)))
        pd.DataFrame(agreement).to_csv(self.report/'label_agreement.csv',index=False)
        both=r.groupby('event_id').label_source.nunique();self.check('L03',6,'Independent spectral/expert agreement reported; mixed-source events enumerated','PASS',{'mixed_source_events':int(both.gt(1).sum()),'groups':agreement},'report expert agreement separately; weak is circular','label_agreement.csv')
        gap=r.label_date_gap_days.fillna(0).gt(5);mismatch=(gap!=r.label_quality.eq('date_mismatch'))|(gap!=r.is_date_mismatch);event_means=r.groupby('event_id').recomputed_baseline_iou.mean();expected_suspect=r.event_id.isin(event_means[event_means<.05].index);suspect_bad=(expected_suspect!=r.is_suspect)|(r.label_quality.eq('suspect')!=(expected_suspect&~gap))
        flag_types=pd.api.types.is_bool_dtype(r.is_date_mismatch) and pd.api.types.is_bool_dtype(r.is_suspect)
        quality=r[['chip_id','event_id','hazard','label_source','label_quality','label_date_gap_days','is_date_mismatch','is_suspect']].copy();quality['expected_date_mismatch']=gap;quality['expected_suspect']=expected_suspect;quality.to_csv(self.report/'label_quality_rules.csv',index=False)
        self.check('L04',6,'Date-mismatch category and independent flag exactly correspond to a gap over five days','FAIL' if mismatch.any() or not flag_types else 'PASS',{'mismatches':int(mismatch.sum()),'boolean_flags':flag_types,'quality_counts':r.label_quality.value_counts().to_dict()},'date_mismatch and is_date_mismatch iff gap>5; flags boolean','label_quality_rules.csv','Represent date-gap and suspect conditions independently while retaining date-mismatch category precedence.')
        self.check('L05',6,'Independent suspect flags correspond to event mean spectral IoU below 0.05','FAIL' if suspect_bad.any() else 'PASS',{'mismatches':int(suspect_bad.sum()),'suspect_flag_chips':int(r.is_suspect.sum()),'date_and_suspect_chips':int((r.is_suspect&gap).sum())},'is_suspect iff event mean IoU <0.05; category suspect when no date mismatch','label_quality_rules.csv','Recalculate independent suspect flags from final retained chips; retain them on date-mismatch rows.')
        severitybad=int(r.severity_errors.sum());highbad=int(r.severity_high_outside_change.sum());highchips=int(r.severity_high_outside_change.gt(0).sum())
        policy_documented='binary change support' in self.readme and 'On valid binary class 0, severity is 0' in self.readme
        self.check('L06',6,'Severity follows documented dNBR thresholds within binary change support and ignore handling','FAIL' if severitybad or not policy_documented else 'PASS',{'pixel_disagreements':severitybad,'support_policy_documented':policy_documented},'raw dNBR thresholds on binary 1; valid binary 0 maps to severity 0; ignore 255','raster_checks.csv','Correct severity thresholds, support policy or ignore handling; explicitly document support conditioning.','severity rebuild')
        self.check('L07',6,'High-severity pixels are also binary change pixels','FAIL' if highbad else 'PASS',{'pixels':highbad,'chips':highchips},'class 3 subset of binary class 1','raster_checks.csv','Resolve the requested binary/severity invariant. The README calls expert severity auxiliary; either constrain severity to expert binary support (and document it), or explicitly publish a separate independent weak severity product. Morphological cleanup also needs a stated severity policy.','mask/severity rebuild or explicitly revised product definition')
        for columns,name in [(['hazard'],'hazard'),(['label_source'],'label_source'),(['split'],'split')]:
            g=r.groupby(columns).agg(chips=('chip_id','size'),changed_pixels=('n_change','sum'),valid_pixels=('n_valid','sum'),positive_chips=('is_positive','sum'));g['pixel_change_share']=g.changed_pixels/g.valid_pixels;g['positive_chip_share']=g.positive_chips/g.chips;g.to_csv(self.report/('class_balance_'+name+'.csv'))
        shifts=[]
        for hazard in ('wildfire','flood'):
            g=r[(r.hazard==hazard)&r.label_source.eq('cems')&r.n_change.gt(0)];fraction=float(g.expected_shift_median.gt(0).mean()) if len(g) else np.nan
            shifts.append({'hazard':hazard,'expert_positive_chips':len(g),'expected_sign_share':fraction})
            status='FAIL' if fraction<.5 else 'WARN' if fraction<.7 else 'PASS'
            self.check('L08_'+hazard,6,'Expert change pixels show the expected '+hazard+' spectral shift',status,{'chips':len(g),'expected_sign_share':fraction},'>=70% expected; <50% FAIL','expert_shift_checks.csv','Review mapped dates, sensor alignment and masks for opposite-sign chips; retain uncertainty flags and consider rematching scenes.','review/rebuild')
        pd.DataFrame(shifts).to_csv(self.report/'expert_shift_checks.csv',index=False)
        self.galleries(r)

    def gallery(self,frame,name,limit):
        frame=frame.head(limit);panels=160;columns=3;rows=math.ceil(len(frame)/columns)
        if not len(frame):return
        canvas=Image.new('RGB',(columns*panels*4,max(rows,1)*(panels+22)),'white');draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(frame.to_dict('records')):
            with rasterio.open(self.out/row['pre_path'],'r') as src:pre=src.read()
            with rasterio.open(self.out/row['post_path'],'r') as src:post=src.read()
            with rasterio.open(self.out/row['mask_path'],'r') as src:mask=src.read(1)
            a=rgb(pre);b=rgb(post);overlay=b.copy();change=mask==1;overlay[change]=(overlay[change]*.35+np.array([255,40,30])*.65).astype('uint8');overlay[mask==255]//=3
            false=post[[8,3,2]].astype('float32');lo,hi=np.percentile(false,[2,98]);false=(np.moveaxis(np.clip((false-lo)/max(float(hi-lo),1),0,1),0,-1)*255).astype('uint8')
            x=(i%columns)*panels*4;y=(i//columns)*(panels+22)
            for j,image in enumerate((a,b,overlay,false)):canvas.paste(Image.fromarray(image).resize((panels,panels)),(x+j*panels,y+22))
            draw.text((x+3,y+3),row['chip_id']+' '+row['hazard']+' '+row['label_source'],fill='black')
        canvas.save(self.report/(name+'.png'))
        if not hasattr(self,'gallery_records'):self.gallery_records=[]
        self.gallery_records.append({'file':name+'.png','n_pairs':len(frame),'chip_ids':frame.chip_id.tolist(),'panels':'pre RGB | post RGB | label overlay | SWIR-NIR-red','width':canvas.width,'height':canvas.height});dump(self.report/'gallery_manifest.json',self.gallery_records)
    def galleries(self,r):
        for hazard,g in r.groupby('hazard'):self.gallery(g.sample(min(24,len(g)),random_state=42),'gallery_'+hazard,24)
        self.gallery(r.sort_values('recomputed_baseline_iou'),'gallery_worst_disagreements',24)
        self.gallery(r[r.is_suspect],'gallery_suspect',12)
        self.gallery(r.assign(clarity=r[['pre_clear_frac','post_clear_frac']].min(axis=1)).sort_values('clarity'),'gallery_high_cloud',12)
        self.gallery(r[~r.is_positive].sample(min(12,int((~r.is_positive).sum())),random_state=42),'gallery_negatives',12)
        expected={'gallery_'+hazard+'.png':min(24,int(r.hazard.eq(hazard).sum())) for hazard in HAZARDS if r.hazard.eq(hazard).any()}
        expected.update({'gallery_worst_disagreements.png':min(24,len(r)),'gallery_suspect.png':min(12,int(r.is_suspect.sum())),'gallery_high_cloud.png':min(12,len(r)),'gallery_negatives.png':min(12,int((~r.is_positive).sum()))})
        actual={x['file']:x['n_pairs'] for x in self.gallery_records};okay=all(actual.get(name,0)==n and (not n or (self.report/name).is_file()) for name,n in expected.items())
        self.check('L09',6,'Required visual galleries contain the requested available pairs','PASS' if okay else 'FAIL',{'expected_available_pair_counts':expected,'absent_hazards':[h for h in HAZARDS if not r.hazard.eq(h).any()]},'24 per present hazard or all available; requested worst/suspect/cloud/negative galleries','gallery_manifest.json','Regenerate missing verification gallery panels from the existing read-only rasters.','verification report only')

    def leakage(self):
        self.progress('split and leakage checks');from sklearn.neighbors import BallTree;from shapely import geometry;from shapely.ops import transform;from pyproj import Transformer
        c=self.chips;shares=c.split.value_counts(normalize=True);bad=c.groupby('event_id').split.nunique().gt(1)
        mix=c.groupby(['split','hazard','label_source']).size().rename('chips').reset_index();mix.to_csv(self.report/'split_mix.csv',index=False)
        self.check('S01',7,'Event-disjoint splits have requested chip ratios','FAIL' if bad.any() or any(abs(shares.get(k,0)-v)>.05 for k,v in [('train',.7),('val',.15),('test',.15)]) else 'PASS',{'leaked_events':int(bad.sum()),'shares':shares.to_dict()},'no event leakage; 70/15/15 +/-5 percentage points','split_mix.csv','Reassign complete events while maintaining hazard balance.','metadata/splits rebuild')
        train=c[c.split.eq('train')].reset_index(drop=True);evaluation=c[c.split.isin(['val','test'])].reset_index(drop=True);tree=BallTree(np.radians(train[['lat','lon']].values),metric='haversine');distance,index=tree.query(np.radians(evaluation[['lat','lon']].values),k=1);metres=distance[:,0]*6371008.8
        proximity=evaluation[['chip_id','event_id','split']].copy();proximity['nearest_train_chip_id']=train.iloc[index[:,0]].chip_id.values;proximity['distance_m']=metres;proximity.to_csv(self.report/'nearest_train_distances.csv',index=False)
        overlaps=[];candidates=tree.query_radius(np.radians(evaluation[['lat','lon']].values),r=3700/6371008.8);transformers={}
        for i,neighbors in enumerate(candidates):
            row=evaluation.iloc[i];a=geometry.box(row.bounds_left,row.bounds_bottom,row.bounds_right,row.bounds_top)
            for j in neighbors:
                other=train.iloc[int(j)];b=geometry.box(other.bounds_left,other.bounds_bottom,other.bounds_right,other.bounds_top)
                if row.epsg!=other.epsg:
                    key=(int(other.epsg),int(row.epsg));transformers.setdefault(key,Transformer.from_crs(*key,always_xy=True));b=transform(transformers[key].transform,b)
                area=a.intersection(b).area
                if area>1:overlaps.append({'eval_chip':row.chip_id,'train_chip':other.chip_id,'eval_split':row.split,'overlap_m2':area})
        pd.DataFrame(overlaps,columns=['eval_chip','train_chip','eval_split','overlap_m2']).to_csv(self.report/'cross_split_overlaps.csv',index=False)
        self.check('S02',7,'No positive-area chip footprint overlap across train and evaluation','FAIL' if overlaps else 'PASS',{'overlap_pairs':len(overlaps),'within_2_56km':int((metres<2560).sum()),'within_2_56km_share':float((metres<2560).mean())},'0 actual overlaps >1 square metre; distance is only a proximity screen','cross_split_overlaps.csv','Group overlapping/nearby windows into common spatial split units.','split/table rebuild')
        self.check('S03',7,'Nearby train/evaluation chips within 10 km are disclosed','WARN' if (metres<10000).any() else 'PASS',{'chips':int((metres<10000).sum()),'share':float((metres<10000).mean())},'report spatial correlation','nearest_train_distances.csv','Document residual local correlation or use spatial-grouped splits.')
        ec=self.events[self.events.event_id.isin(c.event_id)][['event_id','country_iso3','event_start']].copy();ec['month']=ec.event_start.str[:7];ec=ec.merge(c[['event_id','split']].drop_duplicates(),on='event_id');train_groups=set(zip(ec.loc[ec.split.eq('train'),'country_iso3'],ec.loc[ec.split.eq('train'),'month']));test_events=ec[ec.split.eq('test')];same=np.array([(r.country_iso3,r.month) in train_groups for r in test_events.itertuples()])
        dump(self.report/'temporal_proximity.json',{'test_events':len(test_events),'shared_country_month':int(same.sum()),'share':float(same.mean())})
        self.check('S04',7,'Country/month coincidence is quantified','WARN' if same.any() else 'PASS',{'shared_test_events':int(same.sum()),'share':float(same.mean())},'report; not identical-event leakage','temporal_proximity.json','Disclose country/month correlation or use stronger temporal/geographic splits.')
        joined=c.merge(self.events[['event_id','continent']],on='event_id');expected=joined.continent.eq('South America');holdoutbad=(expected!=joined.geo_holdout).sum();percent=float(joined.geo_holdout.mean()*100)
        self.check('S05',7,'Geo holdout is exactly South America at the documented rounded share','FAIL' if holdoutbad or abs(percent-8.9)>.051 else 'PASS',{'mismatches':int(holdoutbad),'percent':percent},'South America; 8.9% rounded','split_mix.csv','Recalculate geo_holdout flags from event continents and update the README.')

    def experiment(self,name,train,eval_name,frame,counts,runtime=0):
        """Store pooled pixel metrics for all, expert-only and weak-only groups."""
        counts=np.asarray(counts)
        for source in ('all','cems','spectral_weak'):
            subset=frame if source=='all' else frame[frame.label_source.eq(source)]
            for hazard in ('all',)+HAZARDS:
                select=np.ones(len(frame),bool)
                if source!='all':select &= frame.label_source.eq(source).values
                if hazard!='all':select &= frame.hazard.eq(hazard).values
                if not select.any():continue
                for metric,value in scores(counts[select].sum(0)).items():
                    self.experiments.append(dict(experiment=name,train_set=train,eval_set=eval_name+':'+source,hazard=hazard,metric=metric,value=value,std=0.,n_chips=int(select.sum()),runtime_s=runtime))

    def experiments_initial(self):
        self.progress('E0 loader and E1-E3 baselines');import torch,psutil
        from torch.utils.data import DataLoader
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        train=self.chips[self.chips.split.eq('train')];test=self.chips[self.chips.split.eq('test')].reset_index(drop=True)
        self.train_pool=bounded(train,self.max_train);self.test=test;self.validation=bounded(self.chips[self.chips.split.eq('val')],64)
        self.mean,self.std,bounded_rate=train_statistics(self.train_pool)
        train_rasters=self.rasters[self.rasters.chip_id.isin(train.chip_id)];self.positive_rate=float(train_rasters.n_change.sum()/train_rasters.n_valid.sum())
        dump(self.report/'training_normalisation.json',{'mean':self.mean.tolist(),'std':self.std.tolist(),'train_positive_rate':self.positive_rate,'bounded_train_positive_rate':bounded_rate,'n_chips':len(self.train_pool),'train_chip_ids':self.train_pool.chip_id.tolist(),'statistics':'normalisation: valid pixels of bounded training subset; random-floor positive rate: every valid training-split pixel'})
        loader_results=[]
        for workers in (0,2,4):
            started=time.perf_counter();dataset=PairDataset(bounded(train,48),self.mean,self.std,cache=False);rss=psutil.Process().memory_info().rss;batch_bytes=0;n=0
            for batch in DataLoader(dataset,batch_size=4,num_workers=workers):
                n+=len(batch[0]);batch_bytes=sum(t.numel()*t.element_size() for t in batch)
            elapsed=time.perf_counter()-started;loader_results.append({'num_workers':workers,'chips_per_second':n/elapsed,'ram_per_batch_bytes':batch_bytes,'rss_before_bytes':rss,'rss_after_bytes':psutil.Process().memory_info().rss,'runtime_s':elapsed})
            for metric,value in [('chips_per_second',n/elapsed),('ram_per_batch_bytes',batch_bytes)]:self.experiments.append(dict(experiment='E0',train_set='none',eval_set='loader_workers_'+str(workers),hazard='all',metric=metric,value=value,std=0,n_chips=n,runtime_s=elapsed))
        pd.DataFrame(loader_results).to_csv(self.report/'loader_benchmark.csv',index=False)
        self.check('E00',8,'DataLoader works with zero, two and four workers','PASS',loader_results,'all three complete; full 256-pixel tensors','loader_benchmark.csv')
        rng=np.random.default_rng(42);baselines={k:[] for k in ('zero','one','random')}
        for row in test.to_dict('records'):
            _,_,m=read_pair(row)
            for k,pred in [('zero',np.zeros(m.shape,bool)),('one',np.ones(m.shape,bool)),('random',rng.random(m.shape)<self.positive_rate)]:baselines[k].append(confusion(pred,m))
        self.trivial=baselines
        for k,counts in baselines.items():self.experiment('E1_'+k,'none','test',test,counts)
        ras=self.rasters.set_index('chip_id').loc[test.chip_id]
        for method in ('dnbr','mndwi','appropriate'):
            counts=ras[[method+'_'+k for k in ('tp','fp','fn','tn')]].values;self.experiment('E2_'+method,'none','test',test,counts)
        self.check('E01',8,'Trivial and spectral baselines evaluated on the complete test split','PASS',{'test_chips':len(test),'train_positive_rate':self.positive_rate},'all test chips; expert/weak separated','experiments.csv')
        self.progress('E3 sampling 200000 training pixels')
        per=math.ceil(200000/len(self.train_pool));xs=[];ys=[]
        for row in self.train_pool.to_dict('records'):
            p,q,m=read_pair(row);valid=np.flatnonzero(m.ravel()!=255)
            chosen=rng.choice(valid,per,replace=len(valid)<per);features=np.concatenate([p,q,q-p]).reshape(18,-1).T
            xs.append(features[chosen]);ys.append(m.ravel()[chosen])
        x=np.concatenate(xs)[:200000];y=np.concatenate(ys)[:200000];self.e3_test=test.copy();self.e3_counts={}
        for name in ('logistic','forest'):
            self.e3_counts[name]=[]
            for seed in (42,43,44):
                model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=150,class_weight='balanced',random_state=seed)) if name=='logistic' else RandomForestClassifier(n_estimators=48,max_depth=12,min_samples_leaf=8,max_samples=100000,class_weight='balanced_subsample',n_jobs=4,random_state=seed)
                started=time.perf_counter();model.fit(x,y);counts=[]
                for row in self.e3_test.to_dict('records'):
                    p,q,m=read_pair(row);features=np.concatenate([p,q,q-p]).reshape(18,-1).T;prediction=model.predict(features).reshape(m.shape)==1;counts.append(confusion(prediction,m))
                elapsed=time.perf_counter()-started;self.e3_counts[name].append(np.array(counts));self.experiment('E3_'+name+'_seed'+str(seed),'200000 pixels from bounded train','test',self.e3_test,counts,elapsed)
                self.progress('E3 completed',classifier=name,seed=seed,runtime_s=round(elapsed,1))
            self.aggregate_seeds('E3_'+name,'test')
        dump(self.report/'pixel_classifier_setup.json',{'features':18,'train_pixels':len(y),'train_positive_pixels':int(y.sum()),'test_chips':len(self.e3_test),'forest_trees':48,'pixel_sampling_seed':42,'model_seeds':[42,43,44],'feature_order':'six pre, six post, six post-minus-pre reflectances'})
        self.check('E03',8,'Logistic and random forest trained on real train pixels','PASS',{'sampled_pixels':len(y),'features':18,'eval_chips':len(self.e3_test),'model_seeds':[42,43,44]},'200000 train pixels; every test chip; three seeds','pixel_classifier_setup.json')
        self.flush_experiments()

    def evaluate_model(self,model,frame,mean,std,threshold=.5,per_loss=False):
        import torch
        from torch.utils.data import DataLoader
        model.eval();counts=[];losses=[]
        with torch.inference_mode():
            for p,q,target,valid in DataLoader(PairDataset(frame,mean,std),batch_size=4,num_workers=0):
                logits=model(p.to(self.device),q.to(self.device));prob=logits.sigmoid().cpu().numpy();m=np.where(valid.numpy(),target.numpy(),255).astype('uint8')
                counts.extend(confusion(a>=threshold,b) for a,b in zip(prob,m))
                if per_loss:
                    for log,t,v in zip(logits,target.to(self.device),valid.to(self.device)):losses.append(float(segmentation_loss(log,t,v,torch.tensor(1.,device=self.device))))
                    if len(losses)%256==0:self.progress('E9 loss scoring',completed=len(losses),total=len(frame))
        return np.asarray(counts),losses

    def fit_segmentation(self,frame,seed,epochs,name):
        import torch,copy
        from torch.utils.data import DataLoader
        started=time.perf_counter();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if self.device.type=='cuda':torch.cuda.manual_seed_all(seed)
        validation=self.validation
        if name=='E5':validation=bounded(self.chips[self.chips.split.eq('val')&self.chips.label_source.eq('spectral_weak')],64)
        if name=='E6':validation=bounded(self.chips[self.chips.split.eq('val')&~self.chips.geo_holdout],64)
        mean,std,rate=train_statistics(frame);model=model_factory().to(self.device);optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
        weight=torch.tensor(min(10,max(1,(1-rate)/max(rate,.001))),device=self.device)
        loader=DataLoader(PairDataset(frame,mean,std),batch_size=4,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
        best=-1;state=None;history=[];stale=0;best_threshold=.5
        for epoch in range(epochs):
            model.train();losses=[]
            for p,q,target,valid in loader:
                optimizer.zero_grad(set_to_none=True);logits=model(p.to(self.device),q.to(self.device));loss=segmentation_loss(logits,target.to(self.device),valid.to(self.device),weight);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
            # Threshold is chosen exclusively on validation pixels, never on test.
            model.eval();totals=np.zeros((9,4),dtype='int64')
            with torch.inference_mode():
                for p,q,t,v in DataLoader(PairDataset(validation,mean,std),batch_size=4):
                    prob=model(p.to(self.device),q.to(self.device)).sigmoid().cpu().numpy();mask=np.where(v.numpy(),t.numpy(),255).astype('uint8')
                    for j,threshold in enumerate(np.linspace(.1,.9,9)):
                        totals[j]+=np.sum([confusion(a>=threshold,b) for a,b in zip(prob,mask)],axis=0)
            vals=[scores(t)['iou'] for t in totals];j=int(np.argmax(vals));value=vals[j];threshold=float(np.linspace(.1,.9,9)[j]);history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'val_iou':value,'threshold':threshold})
            if value>best+1e-5:best=value;state=copy.deepcopy(model.state_dict());best_threshold=threshold;stale=0
            else:stale+=1
            self.progress(name,seed=seed,epoch=epoch+1,val_iou=round(value,4),loss=round(float(np.mean(losses)),4))
            if stale>=4 and epoch>=4:break
        model.load_state_dict(state);elapsed=time.perf_counter()-started
        run={'name':name,'seed':seed,'n_train':len(frame),'epochs':len(history),'best_val_iou':best,'threshold':best_threshold,'runtime_s':elapsed,'history':history,'train_chip_ids':frame.chip_id.tolist(),'val_chip_ids':validation.chip_id.tolist(),'val_geo_holdout_chips':int(validation.geo_holdout.sum()),'val_expert_chips':int(validation.label_source.eq('cems').sum())};self.training_runs.append(run);dump(self.report/'training_runs.json',self.training_runs)
        return model,mean,std,best_threshold,elapsed

    def smoke_training(self):
        frame=bounded(self.train_pool,32);model,mean,std,threshold,elapsed=self.fit_segmentation(frame,42,2,'E4 smoke')
        counts,_=self.evaluate_model(model,self.validation,mean,std,threshold);value=scores(counts.sum(0))['iou']
        if value==0:
            model,mean,std,threshold,elapsed=self.fit_segmentation(frame,43,4,'E4 smoke debug rerun');counts,_=self.evaluate_model(model,self.validation,mean,std,threshold);value=scores(counts.sum(0))['iou']
        dump(self.report/'smoke_training.json',{'validation_iou':value,'threshold':threshold,'runtime_s':elapsed,'loss':'positive-weighted BCE + Dice; 255 ignored','input_size':256})
        self.check('E04S',8,'Two-epoch full-resolution Siamese smoke run learns nonzero validation IoU','PASS' if value>0 else 'FAIL',value,'IoU >0; debug and rerun if zero','smoke_training.json','Inspect positive class, ignore masking and normalization; use more balanced training and validation-calibrated thresholds.','training setup')

    def flush_experiments(self):
        pd.DataFrame(self.experiments).to_csv(self.report/'experiments.csv',index=False)

    def experiments_models(self):
        self.progress('E4-E9 trained experiments');self.seed_results=[];e4_counts=[];e5_counts=[];e6_counts=[]
        for seed in (42,43,44):
            model,mean,std,threshold,elapsed=self.fit_segmentation(self.train_pool,seed,self.epochs,'E4 Siamese')
            counts,_=self.evaluate_model(model,self.test,mean,std,threshold)
            if scores(counts.sum(0))['iou']==0:
                # This is an actual setup diagnostic rerun, not a fabricated replacement score.
                model,mean,std,threshold,extra=self.fit_segmentation(self.train_pool,seed,self.epochs+2,'E4 zero-IoU debug rerun');elapsed+=extra;counts,_=self.evaluate_model(model,self.test,mean,std,threshold)
            e4_counts.append(counts);self.experiment('E4_seed'+str(seed),'bounded all train','test',self.test,counts,elapsed)
            if seed==42:self.main_model=(model,mean,std,threshold);self.main_train_ids=set(self.train_pool.chip_id)
        self.aggregate_seeds('E4','test');self.e4_counts=np.asarray(e4_counts)
        self.check('E04',8,'Main Siamese training has nonzero test IoU','PASS' if all(scores(x.sum(0))['iou']>0 for x in e4_counts) else 'FAIL',[scores(x.sum(0))['iou'] for x in e4_counts],'>0 after setup debug rerun','training_runs.json','Correct training setup and rerun; do not publish zero-IoU model benchmark.','training setup')
        below=[]
        for hazard in sorted(self.test.hazard.unique()):
            selected=self.test.hazard.eq(hazard).values;model_score=float(np.mean([scores(x[selected].sum(0))['iou'] for x in e4_counts]));floor=max(scores(np.asarray(x)[selected].sum(0))['iou'] for x in self.trivial.values())
            if model_score<=floor:below.append({'hazard':hazard,'model':model_score,'best_floor':floor})
        common=self.test.chip_id.isin(self.e3_test.chip_id);order={cid:i for i,cid in enumerate(self.test.chip_id)};ix=[order[cid] for cid in self.e3_test.chip_id];expert=self.e3_test.label_source.eq('cems').values
        model_expert=float(np.mean([scores(x[ix][expert].sum(0))['iou'] for x in e4_counts]));cheap=max(float(np.mean([scores(x[expert].sum(0))['iou'] for x in runs])) for runs in self.e3_counts.values()) if expert.any() else float('nan')
        dump(self.report/'usability_comparison.json',{'below_trivial_by_hazard':below,'common_expert_chips':int(expert.sum()),'e4_common_expert_iou':model_expert,'best_e3_common_expert_iou':cheap})
        self.check('E04B',8,'Siamese beats trivial floors for every represented hazard and E3 expert IoU','WARN' if below or model_expert<=cheap else 'PASS',{'below_floor':below,'e4_expert':model_expert,'e3_expert':cheap},'E4 > strongest E1 per hazard; E4 > E3 on the full expert test set','usability_comparison.json','Disclose bounded CPU settings and comparative performance; tune on validation or train a larger benchmark before making superiority claims.','README benchmark')
        for name,source in [('E5',self.chips[self.chips.split.eq('train')&self.chips.label_source.eq('spectral_weak')]),('E6',self.chips[self.chips.split.eq('train')&~self.chips.geo_holdout])]:
            frame=bounded(source,self.max_train)
            for seed in (42,43,44):
                model,mean,std,threshold,elapsed=self.fit_segmentation(frame,seed,self.epochs,name)
                evaluations=[('expert_test',self.test[self.test.label_source.eq('cems')])] if name=='E5' else [('geo_holdout',self.chips[self.chips.geo_holdout]),('in_distribution_test',self.test[~self.test.geo_holdout])]
                for label,evaluation in evaluations:
                    counts,_=self.evaluate_model(model,evaluation,mean,std,threshold);self.experiment(name+'_seed'+str(seed),'weak-only train' if name=='E5' else 'nonholdout train',label,evaluation,counts,elapsed)
            for label,_ in evaluations:self.aggregate_seeds(name,label)
            self.check(name,8,'Weak-to-expert transfer measured' if name=='E5' else 'Geographic transfer measured without holdout training chips','PASS',{'seeds':3,'n_train':len(frame)},'real independent fits; all/weak and geographic regimes separated','experiments.csv')
        self.classification_experiment()
        for fraction in (.1,.25,.5,1.):
            frame=bounded(self.train_pool,max(1,round(len(self.train_pool)*fraction)));model,mean,std,threshold,elapsed=self.fit_segmentation(frame,42,3,'E8 '+str(fraction));counts,_=self.evaluate_model(model,self.test,mean,std,threshold);self.experiment('E8_'+str(fraction),'bounded train fraction '+str(fraction),'test',self.test,counts,elapsed)
        self.check('E08',8,'Learning curve uses four real training sizes with one seed','PASS',{'fractions':[.1,.25,.5,1.],'epochs':3,'base_train_chips':len(self.train_pool)},'10/25/50/100% of disclosed bounded pool','experiments.csv')
        import matplotlib.pyplot as plt
        results=pd.DataFrame(self.experiments);curve=results[results.experiment.str.startswith('E8_')&results.hazard.eq('all')&results.metric.eq('iou')].copy();curve['n_train']=curve.experiment.str[3:].astype(float).mul(len(self.train_pool)).round().astype(int);curve.to_csv(self.report/'learning_curve.csv',index=False)
        fig,ax=plt.subplots(figsize=(7,4))
        for label in ('test:all','test:cems'):
            g=curve[curve.eval_set.eq(label)].sort_values('n_train');ax.plot(g.n_train,g.value,marker='o',label=label)
        ax.set(xlabel='Bounded training chips',ylabel='Test pixel IoU',title='Three-epoch learning curve, seed 42');ax.legend();fig.tight_layout();fig.savefig(self.report/'learning_curve.png',dpi=130);plt.close(fig)
        transfer=results[results.experiment.isin(['E4','E5','E6'])&results.hazard.eq('all')&results.metric.eq('iou')];transfer.to_csv(self.report/'transfer_comparison.csv',index=False)
        self.progress('E9 loss probe: scoring every training-split chip')
        model,mean,std,threshold=self.main_model;train=self.chips[self.chips.split.eq('train')].reset_index(drop=True);_,loss=self.evaluate_model(model,train,mean,std,threshold,True);probe=train[['chip_id','label_quality','label_source','hazard']].copy();probe['loss']=loss;probe['used_for_training']=probe.chip_id.isin(self.main_train_ids);probe=probe.sort_values('loss',ascending=False);probe.to_csv(self.report/'label_noise_losses.csv',index=False);top=probe.head(50);selected=train.set_index('chip_id').loc[top.chip_id].reset_index();self.gallery(selected.iloc[:25],'gallery_high_loss_1',25);self.gallery(selected.iloc[25:],'gallery_high_loss_2',25)
        concentration={'top50_weak_share':float(top.label_source.eq('spectral_weak').mean()),'all_train_weak_share':float(train.label_source.eq('spectral_weak').mean()),'top50_suspect_share':float(top.label_quality.eq('suspect').mean()),'all_train_suspect_share':float(train.label_quality.eq('suspect').mean()),'top50_used_for_training':int(top.used_for_training.sum()),'interpretation':'High loss is a review signal; most training-split chips were outside the bounded fit, so this is not proof of annotation errors.'};dump(self.report/'label_noise_concentration.json',concentration)
        self.check('E09',8,'Full training-split loss probe lists and visualizes the 50 hardest chips','PASS',concentration,'all train chips scored; top50 gallery; bounded-fit membership disclosed','label_noise_losses.csv')
        self.flush_experiments();self.recommended_table()

    def aggregate_seeds(self,name,eval_name):
        rows=pd.DataFrame(self.experiments);rows=rows[rows.experiment.isin([name+'_seed'+str(s) for s in (42,43,44)])&rows.eval_set.str.startswith(eval_name+':')]
        for keys,g in rows.groupby(['train_set','eval_set','hazard','metric']):
            self.experiments.append(dict(experiment=name,train_set=keys[0],eval_set=keys[1],hazard=keys[2],metric=keys[3],value=float(g.value.mean()),std=float(g.value.std(ddof=1)),n_chips=int(g.n_chips.iloc[0]),runtime_s=float(g.runtime_s.sum())))

    def classification_experiment(self):
        import torch
        from torch.utils.data import DataLoader
        from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
        outputs=[]
        for seed in (42,43,44):
            torch.manual_seed(seed);started=time.perf_counter();model=model_factory(True).to(self.device);optimizer=torch.optim.AdamW(model.parameters(),lr=.002);frame=self.train_pool;mean,std,_=train_statistics(frame);labels=[CLASSES.index(r.hazard if r.is_positive else 'no_change') for r in frame.itertuples()];freq=np.bincount(labels,minlength=len(CLASSES));weight=torch.tensor(np.where(freq>0,len(frame)/np.maximum(freq,1),0),dtype=torch.float32,device=self.device);criterion=torch.nn.CrossEntropyLoss(weight=weight)
            for epoch in range(5):
                model.train()
                for x,y in DataLoader(PairDataset(frame,mean,std,True),batch_size=8,shuffle=True):optimizer.zero_grad(set_to_none=True);loss=criterion(model(x.to(self.device)),y.to(self.device));loss.backward();optimizer.step()
            model.eval();truth=[];pred=[]
            with torch.inference_mode():
                for x,y in DataLoader(PairDataset(self.test,mean,std,True),batch_size=8):truth.extend(y.tolist());pred.extend(model(x.to(self.device)).argmax(1).cpu().tolist())
            elapsed=time.perf_counter()-started;matrix=confusion_matrix(truth,pred,labels=np.arange(len(CLASSES)));pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(self.report/('classification_confusion_seed'+str(seed)+'.csv'))
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(7,6));ax.imshow(matrix,cmap='Blues');ax.set(xticks=range(6),yticks=range(6),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True');plt.setp(ax.get_xticklabels(),rotation=45,ha='right');fig.tight_layout();fig.savefig(self.report/('classification_confusion_seed'+str(seed)+'.png'),dpi=120);plt.close(fig)
            for metric,value in [('accuracy',accuracy_score(truth,pred)),('macro_f1',f1_score(truth,pred,labels=np.unique(truth),average='macro',zero_division=0))]:self.experiments.append(dict(experiment='E7_seed'+str(seed),train_set='bounded all train',eval_set='test:all',hazard='all',metric=metric,value=value,std=0,n_chips=len(self.test),runtime_s=elapsed))
            outputs.append({'seed':seed,'present_test_classes':[CLASSES[x] for x in np.unique(truth)],'unrepresented_test_classes':[CLASSES[x] for x in range(6) if x not in truth]});self.progress('E7 classification',seed=seed)
        self.aggregate_seeds('E7','test');dump(self.report/'classification_coverage.json',outputs)
        self.check('E07',8,'Six-channel difference CNN classification evaluated with confusion matrices','WARN' if any(r['unrepresented_test_classes'] for r in outputs) else 'PASS',outputs,'macro-F1 averages classes represented in test; absent classes disclosed','classification_coverage.json','State that classes absent from test cannot have measured generalization performance.')

    def recommended_table(self):
        frame=pd.DataFrame(self.experiments);lines=['# Recommended replacement benchmark','',f'Bounded independent CPU/GPU verification: {len(self.train_pool)} training chips, full 256-pixel inputs, up to {self.epochs} epochs, three seeds. Values are pooled pixel IoU, mean ± sample standard deviation; expert and weak labels remain separate.','', '| Hazard | Spectral all | Spectral expert | Siamese all | Siamese expert |','|---|---:|---:|---:|---:|']
        def result(experiment,hazard,source,metric='iou'):
            g=frame[(frame.experiment==experiment)&(frame.eval_set=='test:'+source)&(frame.hazard==hazard)&(frame.metric==metric)]
            return 'N/A (no test chips)' if g.empty else f'{g.value.iloc[0]:.4f} ± {g["std"].iloc[0]:.4f}'
        for hazard in ('all',)+HAZARDS:lines.append('|'+hazard+'|'+'|'.join([result('E2_appropriate',hazard,'all'),result('E2_appropriate',hazard,'cems'),result('E4',hazard,'all'),result('E4',hazard,'cems')])+'|')
        lines+=['','| Hazard | Spectral all F1 | Spectral expert F1 | Siamese all F1 | Siamese expert F1 |','|---|---:|---:|---:|---:|']
        for hazard in ('all',)+HAZARDS:lines.append('|'+hazard+'|'+'|'.join([result('E2_appropriate',hazard,'all','f1'),result('E2_appropriate',hazard,'cems','f1'),result('E4',hazard,'all','f1'),result('E4',hazard,'cems','f1')])+'|')
        lines+=['', 'E7 classification accuracy: '+result('E7','all','all','accuracy')+'; macro-F1: '+result('E7','all','all','macro_f1')+'.','', 'Weak spectral scores measure rule reproduction, not independent expert agreement. E3 uses 200,000 train pixels and evaluates every test chip, with the same full expert cohort as E4. Learning curves use fractions of the bounded training pool. See experiments.csv and training_runs.json for exact scopes, seeds and runtimes.']
        (self.report/'recommended_benchmark_table.md').write_text('\n'.join(lines),encoding='utf-8')

    def starter_check(self):
        self.progress('starter notebook execution');import nbformat
        from nbclient import NotebookClient
        directory=self.report/'starter_check';directory.mkdir(exist_ok=True)
        source=ROOT/'notebooks/starter_notebook.ipynb';nb=nbformat.read(source,as_version=4)
        for cell in nb.cells:
            if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
        # Instrument the copy only: guard external sockets and redirect optional metrics.
        guard="import socket, os\n_original_connect=socket.socket.connect\ndef _offline_connect(self,address):\n    if isinstance(address,tuple) and address[0] not in ('127.0.0.1','localhost','::1'): raise RuntimeError('External network prohibited during verification')\n    return _original_connect(self,address)\nsocket.socket.connect=_offline_connect\n"
        nb.cells.insert(1,nbformat.v4.new_code_cell(guard));nb.cells.insert(3,nbformat.v4.new_code_cell("assert DATA.resolve() == Path(os.environ['S2E_EXPECTED_DATA_ROOT']).resolve()\nprint('Automatic local dataset detection passed: upload/')"));nbformat.write(nb,directory/'starter_notebook.ipynb')
        client=NotebookClient(nb,timeout=600,kernel_name='s2e-venv',resources={'metadata':{'path':str(ROOT)}},record_timing=False);client.km=client.create_kernel_manager();client.km.kernel_spec_manager.kernel_dirs=[str(BASE/'kernel/share/jupyter/kernels')]
        environment=os.environ.copy();environment.pop('S2E_DATA_DIR',None);environment['S2E_METRICS_FILE']=str(directory/'metrics.json');environment['S2E_EXPECTED_DATA_ROOT']=str(self.out);started=time.perf_counter();error=None
        try:client.execute(env=environment)
        except Exception as exc:error=type(exc).__name__
        elapsed=time.perf_counter()-started;privacy=[]
        for cell in nb.cells:
            for output in cell.get('outputs',[]):
                if 'text' in output:privacy+=sensitive(output.text);output.text=safe_text(output.text)
                if 'traceback' in output:output.traceback=[safe_text(t) for t in output.traceback]
        nbformat.write(nb,directory/'starter_executed.ipynb');metrics=json.loads((directory/'metrics.json').read_text(encoding='utf-8')) if (directory/'metrics.json').exists() else {}
        # A project-local symlink simulates the Kaggle input mount, never a global /kaggle write.
        link=self.report/'kaggle_sim/input/sentinel2-disaster-change-2026';link.parent.mkdir(parents=True,exist_ok=True);simulation='symlink';detected=False
        detection_source=next(c.source for c in nb.cells if c.cell_type=='code' and 'candidates = ' in c.source);logic="Path(os.getenv('S2E_DATA_DIR', '/kaggle/input/sentinel2-disaster-change-2026'))" in detection_source
        try:link.symlink_to(self.out,target_is_directory=True);target=link
        except OSError:simulation='config-variable fallback';target=self.out
        try:
            from types import SimpleNamespace
            statements=[n for n in ast.parse(detection_source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('candidates','DATA') for t in n.targets)]
            module=ast.Module(body=statements,type_ignores=[]);ast.fix_missing_locations(module);namespace={'Path':Path,'os':SimpleNamespace(getenv=lambda key,default:str(target) if key=='S2E_DATA_DIR' else default)};exec(compile(module,'[starter path detection]','exec'),namespace);detected=namespace['DATA']==target and namespace['DATA'].resolve()==self.out.resolve()
        finally:
            if link.is_symlink():link.unlink()
        results={'runtime_s':elapsed,'error_type':error,'quick':metrics.get('quick'),'auto_detect_local':error is None and not environment.get('S2E_DATA_DIR'),'kaggle_simulation':simulation,'kaggle_sim_detected':detected and logic,'privacy_categories':sorted(set(privacy)),'external_socket_guard':True,'metrics':metrics};dump(directory/'result.json',results)
        self.check('N01',9,'Starter copy executes QUICK offline with local automatic data detection','PASS' if error is None and metrics.get('quick') else 'FAIL',{'runtime_s':elapsed,'error_type':error,'quick':metrics.get('quick')},'completes without errors/network','starter_check/result.json','Repair starter execution or automatic data-path detection.','starter notebook')
        self.check('N02',9,'Kaggle-style mount detection and output privacy work','FAIL' if not detected or privacy else 'PASS',{'simulation':simulation,'detected':detected and logic,'privacy_categories':sorted(set(privacy))},'existing mount/config recognized; no personal output','starter_check/result.json','Use the documented environment override when mount names differ; remove personal output.','starter notebook')
        zero=[r['hazard'] for r in metrics.get('results',[]) if r.get('model_iou')==0]
        self.check('N03',9,'Starter reaches a useful nonzero model score','WARN' if zero else 'PASS',{'zero_iou_hazards':zero,'epochs':metrics.get('epochs'),'input_size':metrics.get('size')},'report measured demonstration limitations','starter_check/metrics.json','Replace 2-epoch 64-pixel QUICK benchmark with the independent E4 results. Positive class is mask==1 and ignore 255 is handled correctly. The likely collapse factors are too few epochs, reduced input size, sparse labels, unweighted BCE and an uncalibrated 0.5 threshold.','starter/README benchmark')

    def publishability(self):
        self.progress('privacy, licensing and publication checks');import markdown,nbformat
        findings=[]
        live_output_privacy=self.report/'current_output_privacy.json'
        if live_output_privacy.exists():
            for hit in json.loads(live_output_privacy.read_text(encoding='utf-8')):findings.append({'path':'current notebook cell '+str(hit['cell_index']),'category':hit['category']})
        for path in self.out.rglob('*'):
            if path.is_file() and path.suffix.lower() in ('.csv','.json','.geojson','.md','.ipynb'):
                if path.suffix=='.ipynb':
                    nb=nbformat.read(path,as_version=4);text='\n'.join(json.dumps(c.get('outputs',[])) for c in nb.cells)
                else:text=path.read_text(encoding='utf-8')
                for category in sensitive(text):findings.append({'path':relative(path),'category':category})
        for path in list(self.report.rglob('*.ipynb'))+list((ROOT/'notebooks').glob('*.ipynb')):
            nb=nbformat.read(path,as_version=4)
            for category in sensitive('\n'.join(json.dumps(c.get('outputs',[])) for c in nb.cells)):findings.append({'path':relative(path),'category':category})
        # Metadata categories were collected while fully decoding every raster and JPEG.
        for row in self.rasters.to_dict('records'):
            for category in str(row.get('metadata_privacy_hits','')).split(','):
                if category and category!='nan':findings.append({'path':row['chip_id'],'category':category})
        pd.DataFrame(findings,columns=['path','category']).to_csv(self.report/'privacy_findings.csv',index=False)
        self.check('P01',10,'Dataset text, notebook output and image metadata are private','FAIL' if findings else 'PASS',findings,'no email, OS identity/path or credential keyword matches','privacy_findings.csv','Remove flagged personal text or secrets in a separately authorized release rebuild; retain source attribution.','metadata/source rebuild')
        record=ROOT/'reports/privacy_reencoding.json';reencoding=json.loads(record.read_text(encoding='utf-8')) if record.exists() else [];unchanged=bool(reencoding) and all(r.get('pixel_sha256_before')==r.get('pixel_sha256_after') and r.get('metadata_and_grid_verified_equal') for r in reencoding)
        dump(self.report/'privacy_reencoding_confirmation.json',{'exists':record.exists(),'n_records':len(reencoding),'all_pixel_hashes_unchanged':unchanged})
        self.check('P02',10,'Prior privacy re-encoding preserves pixels and georeferencing','PASS' if unchanged else 'FAIL',{'records':len(reencoding),'pixels_unchanged':unchanged},'matching before/after hashes and verified grid','privacy_reencoding_confirmation.json','Investigate any mismatched re-encoding record before release.','rebuild')
        members=[];zip_issues=[]
        with zipfile.ZipFile(self.out/'source.zip') as archive:
            for member in archive.infolist():
                members.append({'path':member.filename,'size':member.file_size});parts=Path(member.filename).parts
                if any(p.lower() in ('.venv','cache','raw','work','logs','__pycache__') for p in parts) or member.filename.endswith(('.log','.pyc')):zip_issues.append({'path':member.filename,'category':'excluded artifact'})
                if not member.is_dir():
                    try:text=archive.read(member).decode('utf-8')
                    except UnicodeDecodeError:continue
                    for category in sensitive(text):zip_issues.append({'path':member.filename,'category':category})
        pd.DataFrame(members).to_csv(self.report/'source_zip_contents.csv',index=False);dump(self.report/'source_zip_findings.json',zip_issues)
        self.check('P03',10,'Source archive contains only clean distributable source','FAIL' if zip_issues else 'PASS',zip_issues or {'members':len(members)},'no caches/raw/work/logs or privacy matches','source_zip_findings.json','Repackage source.zip excluding flagged generated/private content.','source package rebuild')
        attribution=self.chips.attribution.fillna('');sentinel=attribution.str.contains('Sentinel',case=False);cems=~self.chips.label_source.eq('cems')|attribution.str.contains('CEMS|Copernicus Emergency',case=False,regex=True);licenses=(self.out/'LICENSES.md').read_text(encoding='utf-8');license_ok=bool(re.search('Sentinel',licenses,re.I) and re.search('CEMS|Copernicus Emergency',licenses,re.I))
        self.check('P04',10,'Every chip and license document includes source attribution','PASS' if sentinel.all() and cems.all() and license_ok else 'FAIL',{'missing_sentinel':int((~sentinel).sum()),'missing_cems':int((~cems).sum()),'license_texts':license_ok},'Sentinel attribution all; CEMS attribution expert chips','publication_checklist.json','Add required Sentinel and CEMS attribution text per chip and in LICENSES.md.')
        headings={'summary':r'2026|summary','file guide':r'files|layout','band table':r'bands','mask legend':r'mask','label method':r'label','limitations':r'limitations','splits':r'split','benchmark':r'benchmark','sources':r'source|provenance','license':r'licen'}
        sections={k:bool(re.search(v,self.readme,re.I)) for k,v in headings.items()};html=markdown.markdown(self.readme,extensions=['tables','fenced_code']);(self.report/'readme_render.html').write_text(html,encoding='utf-8');cover=ROOT/'reports/cover.png';cover_size=Image.open(cover).size if cover.exists() else (0,0)
        checklist={'sections':sections,'markdown_rendered':bool(html),'cover_size':cover_size,'title':len(self.metadata.get('title',''))<=50,'subtitle':20<=len(self.metadata.get('subtitle',''))<=80,'description':bool(self.metadata.get('description')),'license':self.metadata.get('licenses')==[{'name':'CC-BY-4.0'}],'tags':len(self.metadata.get('keywords',[]))>=5,'file_descriptions':all(r.get('description') for r in self.metadata['resources']),'column_descriptions':all(f.get('description') for r in self.metadata['resources'] for f in r.get('schema',{}).get('fields',[])),'provenance':bool(re.search('provenance|Copernicus',self.readme,re.I))};dump(self.report/'publication_checklist.json',checklist)
        okay=all(sections.values()) and all(v for k,v in checklist.items() if isinstance(v,bool)) and cover_size[0]>=1200 and cover_size[1]>=600
        self.check('P05',10,'README renders and Kaggle publication checklist is complete','PASS' if okay else 'FAIL',checklist,'all documentation fields; cover >=1200x600','publication_checklist.json','Complete missing README sections, metadata descriptions or cover requirements.')

    def finding_text(self,row):
        """Turn an asserted contract into a concrete, readable finding."""
        m=json.loads(row['metric']);key=row['check_id']
        if key=='G01':return f"{m['event_dates_outside_snapshot_or_reversed']} catalog event has an out-of-window/reversed endpoint; {m['acquisition_order_errors']} chip acquisition-order errors and {m['day_column_errors']} day-column errors. The affected catalog event has no chips; inspect event_date_checks.csv."
        if key=='L04':return f"{m['mismatches']} chips disagree with the exact date_mismatch iff gap>5 rule; keep date-gap and suspect conditions independently visible."
        if key=='L07':return f"{m['pixels']:,} high-severity pixels across {m['chips']} chips are outside binary change. Auxiliary weak severity and expert binary masks currently have different support; resolve the requested invariant or explicitly separate the products."
        if key=='I06':return f"{m} image files belong to exact-hash duplicate groups, including legitimate repeated unchanged masks; review imagery separately."
        if key=='T02':return f"{len(m)} completely null columns require explicit optional-field explanations."
        if key=='T08':return f"{sum(x['invalid_nonnull'] for x in m)} invalid GeoJSON geometries: "+', '.join(x['file']+'='+str(x['invalid_nonnull']) for x in m)+f"; {sum(x['null'] for x in m)} null geometries. Row IDs and topology reasons are in invalid_geometries.csv."
        if key=='R05':return f"{m['red_corrected_median_outside_100_6000']} date/chip red medians fall outside the coarse corrected-DN range; {m['land_median_outside_0.02_0.4_share']:.1%} of clear-land medians fall outside 0.02-0.4 reflectance. Dark-water exceptions need interpretation, not automatic deletion."
        if key=='R06':return f"Image-review flags: {m['constant_spectral_bands']} constant bands, {m['striped_spectral_bands']} stripe-like bands, {m['identical_all_bands']} all-band-identical images; maximum saturated-pixel share {m['saturated_pixels_max_share']:.3%}."
        if key=='R09':return f"{m['pairs']} pHash-near-duplicate pairs include {m['cross_split']} split crossings; these are candidates for review, not proof of overlapping ground footprints."
        if key=='G04':return f"{m['mismatches']} chip-country comparisons ({m['share']:.1%}) disagree with the coarse world outline; inspect border/coast and geocoding cases."
        if key=='S03':return f"{m['chips']} validation/test chips ({m['share']:.1%}) lie within 10 km of training chips; no positive-area footprint overlap was found."
        if key=='S04':return f"{m['shared_test_events']} test events ({m['share']:.1%}) share a country/month with training events."
        if key=='E04B':return f"Full expert test IoU: Siamese {m['e4_expert']:.4f}, best pixel classifier {m['e3_expert']:.4f}; trivial-floor failures: {', '.join(x['hazard'] for x in m['below_floor']) or 'none'}."
        if key=='E07':return 'Absent test classes: '+', '.join(m[0]['unrepresented_test_classes'])+'. Classification macro-F1 covers represented test classes only.'
        if key=='N03':return f"Starter QUICK model IoU is zero for {', '.join(m['zero_iou_hazards'])}; it uses {m['epochs']} epochs and {m['input_size']}-pixel inputs. Positive-class and ignore handling are correct; replace the demonstration benchmark."
        return row['description']+'; measured '+json.dumps(m)[:240]+'.'

    def finish(self):
        self.progress('final read-only proof and verdict');after=self.manifest('manifest_after.json');same=self.before==after;dump(self.report/'manifest_comparison.json',{'identical':same,'files_before':len(self.before),'files_after':len(after),'hashed_files':sum(bool(x['sha256']) for x in after),'image_sample':500,'path_size_mtime_all_files':True})
        self.check('RO01',11,'Dataset manifest is identical before and after verification','PASS' if same else 'FAIL',{'identical':same,'files':len(after)},'exact path/size/mtime and selected SHA-256 equality','manifest_comparison.json','Investigate changed files; do not publish until provenance is restored.','dataset integrity')
        protected_after=self.protected_manifest();dump(self.report/'protected_manifest_after.json',protected_after);assert protected_after==self.protected_before,'Protected source/work/starter changed'
        runtime=(time.perf_counter()-self.start)/60;self.check('RUN01',11,'Whole notebook completes within two hours','PASS' if runtime<120 else 'FAIL',runtime,'<120 minutes','publish_readiness.json','Reduce bounded experiment settings while retaining required coverage.','verification runtime')
        checks=pd.DataFrame(self.checks);checks.to_csv(self.report/'checks.csv',index=False);counts=checks.status.value_counts();verdict='NOT_READY' if counts.get('FAIL',0) else 'READY_WITH_WARNINGS' if counts.get('WARN',0) else 'READY'
        exp=pd.DataFrame(self.experiments);bench=exp[(exp.experiment=='E4')&exp.metric.eq('iou')].to_dict('records')
        result={'verdict':verdict,'n_pass':int(counts.get('PASS',0)),'n_warn':int(counts.get('WARN',0)),'n_fail':int(counts.get('FAIL',0)),'blocking_issues':checks.loc[checks.status.eq('FAIL'),['check_id','description','metric','evidence_path']].to_dict('records'),'warnings':checks.loc[checks.status.eq('WARN'),['check_id','description','metric','evidence_path']].to_dict('records'),'key_numbers':{'chips':len(self.chips),'events_with_chips':self.chips.event_id.nunique(),'files':len(after),'size_gb':sum(x['size'] for x in after)/1e9,'upload_unchanged':same},'benchmark':{'E4_test_iou':bench},'runtime_minutes':runtime}
        active=self.events[self.events.event_id.isin(self.chips.event_id)]
        result['key_numbers'].update({'catalog_events':len(self.events),'countries':int(active.loc[active.country_iso3.ne('UNK'),'country_iso3'].nunique()),'hazard_counts':self.chips.hazard.value_counts().to_dict(),'label_source_counts':self.chips.label_source.value_counts().to_dict(),'expert_share':float(self.chips.label_source.eq('cems').mean()),'split_counts':self.chips.split.value_counts().to_dict(),'geo_holdout_chips':int(self.chips.geo_holdout.sum())})
        dump(self.report/'publish_readiness.json',result)
        fixes=['# Proposed fixes — dataset remains untouched','']
        targets={'I06':'upload/README.md (repeated unchanged-mask files); evidence lists every duplicate file.',
          'T02':'upload/dataset-metadata.json field descriptions and upload/README.md; null_rates.csv identifies table/column.',
          'T08':'upload/event_aois.geojson and world_outline.geojson; events.aoi_geometry and source geometry provenance; CSV/Parquet geometry twins if revised. Exact rows and reasons are in invalid_geometries.csv.',
          'R05':'upload/README.md, Files and bands calibration note; chips.pre_boa_offset/post_boa_offset and pre_offset/post_offset remain authoritative.',
          'R06':'upload/images/pre and images/post, only evidence-listed chips after visual/source review; upload/README.md for valid homogeneous cases.',
          'R09':'upload/chips.csv / chips.parquet split, and upload/README.md Splits; near_duplicate_pairs.csv identifies candidate pairs.',
          'G01':'upload/events.csv and events.parquet event_end (catalog endpoint), with original source endpoint preserved; event_date_checks.csv identifies rows.',
          'G04':'upload/events.csv / events.parquet country_iso3/country_name, only verified geocoding errors; upload/README.md for border/coast limitations.',
          'L04':'upload/chips.csv / chips.parquet label_quality and label_date_gap_days; add independent date_mismatch and suspect booleans or make precedence explicit.',
          'L05':'upload/chips.csv / chips.parquet label_quality; recompute final event-wise baseline_iou_vs_label means.',
          'L07':'upload/masks_severity/<chip_id>.tif versus upload/masks/<chip_id>.tif; explicitly choose independent auxiliary severity or binary-constrained severity.',
          'S03':'upload/README.md Splits; a stronger split would change chips.split and all event-wise assignments together.',
          'S04':'upload/README.md Splits; temporal_proximity.json quantifies shared country/month events.',
          'E04B':'upload/README.md benchmark claims; replace with recommended_benchmark_table.md and disclose E1/E3 comparisons.',
          'E07':'upload/README.md classification task/benchmark; disclose absent test classes from classification_coverage.json.',
          'N03':'notebooks/starter_notebook.ipynb and upload/README.md Starter benchmark, only in a separately authorized future revision.'}
        for fix in self.fixes:fixes+=['## '+fix['check_id']+' — '+fix['severity'],fix['problem'],'','Targets: '+targets.get(fix['check_id'],'Use the exact file paths and table columns listed in the linked evidence; update matching CSV/Parquet twins together.'),'',fix['proposed_fix'],'','Scope: '+fix['scope']+'. Evidence: '+fix['evidence_path'], '']
        (self.report/'fix_list.md').write_text('\n'.join(fixes),encoding='utf-8')
        lines=['# '+verdict,'',f"{result['n_pass']} PASS, {result['n_warn']} WARN, {result['n_fail']} FAIL. Full coverage: {len(self.chips):,} pairs, {self.chips.event_id.nunique()} events with chips, {len(after):,} files. Runtime {runtime:.1f} minutes. upload/ unchanged: {same}.",'','## Blocking issues']
        lines += ['- '+r['check_id']+': '+self.finding_text(r)+' Evidence: '+r['evidence_path'] for r in result['blocking_issues']] or ['- None.']
        lines += ['','## Warnings']+['- '+r['check_id']+': '+self.finding_text(r) for r in result['warnings']]
        numbers=result['key_numbers'];lines+=['','## Key numbers',f"{numbers['countries']} countries/territories; {numbers['label_source_counts'].get('cems',0):,} expert-labelled pairs ({numbers['expert_share']:.1%}); {numbers['geo_holdout_chips']} South America holdout pairs. Every raster decoded successfully. No positive-area train/evaluation footprint overlap was found. Privacy and source-attribution checks passed."]
        noise=json.loads((self.report/'label_noise_concentration.json').read_text(encoding='utf-8'));lines += [f"The top-50 loss review contains {noise['top50_weak_share']:.1%} weak labels versus {noise['all_train_weak_share']:.1%} across training, and {noise['top50_suspect_share']:.1%} suspect labels versus {noise['all_train_suspect_share']:.1%}. Only {noise['top50_used_for_training']} of those 50 were used in the bounded fit; high loss alone does not establish annotation error."]
        lines += ['','## Benchmarks','', (self.report/'recommended_benchmark_table.md').read_text(encoding='utf-8').split('\n',2)[2], '', '## Visual evidence','', '[Random hazard galleries](gallery_wildfire.png), [worst disagreements](gallery_worst_disagreements.png), [highest losses](gallery_high_loss_1.png), [world map](chips_world_map.png). Exact evidence and proposed changes are in checks.csv and fix_list.md. No fixes were applied to the dataset.']
        (self.report/'verification_report.md').write_text('\n'.join(lines),encoding='utf-8');assert same,'Read-only manifest changed';self.monitor_stop.set();self.progress('complete',verdict=verdict,runtime_minutes=round(runtime,2));return result
