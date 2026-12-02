"""Generate and execute the offline teaching notebook with real subset metrics."""
from . import config
import json,os,time
import nbformat
from nbclient import NotebookClient
from .http import atomic
INTRO='''# Sentinel-2 Disaster Change 2026
Explore aligned image pairs, inspect expert and weak labels, compare spectral change detection to a small shared-encoder Siamese U-Net. Masks use 255 for ignored pixels. All normalisation statistics come from the training split. QUICK is the CPU demonstration; set it false for a larger GPU exercise. The packaged QUICK results are an illustrative subset, and weak-label scores are circular.
'''
SETUP='''import os, json, time, random, inspect, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from skimage.morphology import opening, remove_small_objects
warnings.filterwarnings('ignore', category=FutureWarning)
STARTED = time.perf_counter()
QUICK = True
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 1))
candidates = [Path(os.getenv('S2E_DATA_DIR', '/kaggle/input/sentinel2-disaster-change-2026')), Path('upload'), Path('../upload')]
DATA = next(p for p in candidates if (p / 'chips.csv').exists())
chips = pd.read_csv(DATA / 'chips.csv')
events = pd.read_csv(DATA / 'events.csv')
scenes = pd.read_csv(DATA / 'scenes.csv')
assert len(chips) > 0 and not chips.groupby('event_id')['split'].nunique().gt(1).any()
print({'events_with_chips': chips.event_id.nunique(), 'chips': len(chips), 'hazards': chips.hazard.value_counts().to_dict()})
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device.type)
'''
EDA='''fig, axes = plt.subplots(2, 2, figsize=(13, 8))
try:
    import geopandas as gpd
    gpd.read_file(DATA / 'world_outline.geojson').plot(ax=axes[0,0], color='whitesmoke', edgecolor='gray', linewidth=.3)
except (ImportError, OSError):
    axes[0,0].set_xlim(-180,180); axes[0,0].set_ylim(-90,90)
active = events[events.event_id.isin(chips.event_id)]
for h, group in active.groupby('hazard'):
    axes[0,0].scatter(group.centroid_lon, group.centroid_lat, s=12, label=h)
axes[0,0].legend(); axes[0,0].set_title('Events, longitude / latitude')
chips.hazard.value_counts().plot.bar(ax=axes[0,1], title='Chip pairs by event hazard')
pd.read_csv(DATA / 'daily_counts.csv').groupby('month')['chips'].sum().plot.bar(ax=axes[1,0], title='Chips by event month')
chips[['pre_clear_frac','post_clear_frac']].plot.hist(ax=axes[1,1], bins=12, alpha=.5, title='Clear fractions')
plt.tight_layout(); plt.show()
print(chips.groupby(['hazard','label_source']).size().rename('chips').to_string())
'''
VIS='''def display_rgb(a):
    a = a[[2,1,0]].astype('float32').transpose(1,2,0)
    lo, hi = np.percentile(a, [2,98])
    return np.clip((a-lo) / max(hi-lo,1),0,1)
fig, axes = plt.subplots(6,3,figsize=(11,18))
for axrow, (_, row) in zip(axes, chips.sample(n=min(6,len(chips)),random_state=SEED).iterrows()):
    with rasterio.open(DATA / row.pre_path) as f: pre = f.read()
    with rasterio.open(DATA / row.post_path) as f: post = f.read()
    with rasterio.open(DATA / row.mask_path) as f: mask = f.read(1)
    axrow[0].imshow(display_rgb(pre)); axrow[1].imshow(display_rgb(post))
    axrow[2].imshow(np.ma.masked_equal(mask,255),vmin=0,vmax=1,cmap='Reds')
    axrow[0].set_title(row.hazard + ' / ' + row.label_source)
    for ax in axrow: ax.axis('off')
axes[0,1].set_title('After'); axes[0,2].set_title('Change; ignored pixels masked')
plt.tight_layout(); plt.show()
'''
BASELINE='''# Six spectral inputs; stored SCL is not passed to the model.
INPUT_BANDS = [1,2,3,4,9,10]
def load_pair(row, size=256):
    with rasterio.open(DATA / row.pre_path) as f: pre=f.read(INPUT_BANDS).astype('float32')
    with rasterio.open(DATA / row.post_path) as f: post=f.read(INPUT_BANDS).astype('float32')
    with rasterio.open(DATA / row.mask_path) as f: mask=f.read(1)
    pre=pre*row.pre_scale+row.pre_offset; post=post*row.post_scale+row.post_offset
    if size != 256:
        pre=torch.nn.functional.interpolate(torch.from_numpy(pre)[None],size=(size,size),mode='bilinear',align_corners=False)[0].numpy()
        post=torch.nn.functional.interpolate(torch.from_numpy(post)[None],size=(size,size),mode='bilinear',align_corners=False)[0].numpy()
        mask=torch.nn.functional.interpolate(torch.from_numpy(mask.astype('float32'))[None,None],size=(size,size),mode='nearest')[0,0].numpy().astype('uint8')
    return pre,post,mask
def nd(a,b):
    return np.divide(a-b,a+b,out=np.zeros_like(a),where=np.abs(a+b)>1e-6)
def spectral_baseline(pre,post,hazard):
    if hazard == 'wildfire':
        prediction=(nd(pre[3],pre[5])-nd(post[3],post[5])) >= .27
    else:
        prediction=(nd(post[1],post[4])>0)&(nd(pre[1],pre[4])<=0)
    options={'max_size':19} if 'max_size' in inspect.signature(remove_small_objects).parameters else {'min_size':20}
    return remove_small_objects(opening(prediction,np.ones((3,3),bool)),**options)
def confusion(prediction,mask):
    valid=mask!=255; target=mask==1
    return np.array([np.sum(prediction&target&valid), np.sum(prediction&~target&valid), np.sum(~prediction&target&valid)],dtype='float64')
def scores(counts):
    tp,fp,fn=counts
    return (float(tp/(tp+fp+fn)) if tp+fp+fn else 1., float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 1.)
def subset(frame, count):
    # Keep hazard representation in small, deterministic CPU subsets.
    parts=[]
    for h,group in frame.groupby('hazard'):
        parts.append(group.sample(min(len(group),max(1,count//max(1,frame.hazard.nunique()))),random_state=SEED))
    return pd.concat(parts).reset_index(drop=True) if parts else frame.copy()
train_rows=subset(chips[chips.split=='train'],64 if QUICK else 512)
val_rows=subset(chips[chips.split=='val'],32 if QUICK else 128)
test_rows=subset(chips[chips.split=='test'],64 if QUICK else 256)
assert len(train_rows) and len(val_rows) and len(test_rows), 'Each split needs an event with chips'
baseline_counts={}; expert_counts={}
for row in test_rows.itertuples():
    pre,post,mask=load_pair(row)
    counts=confusion(spectral_baseline(pre,post,row.hazard),mask)
    baseline_counts[row.hazard]=baseline_counts.get(row.hazard,np.zeros(3))+counts
    if row.label_source=='cems': expert_counts[row.hazard]=expert_counts.get(row.hazard,np.zeros(3))+counts
print('Spectral baseline test IoU / F1:', {h:scores(c) for h,c in baseline_counts.items()})
print('Independent CEMS subset IoU / F1:', {h:scores(c) for h,c in expert_counts.items()})
'''
MODEL='''# Normalise using clear training pixels only, from both dates.
SIZE = 64 if QUICK else 256
sums=np.zeros(6); squares=np.zeros(6); count=0
for row in train_rows.itertuples():
    p,q,m=load_pair(row,SIZE); valid=m!=255
    for image in (p,q):
        values=image[:,valid].astype('float64'); sums+=values.sum(1); squares+=(values*values).sum(1); count+=values.shape[1]
mean=(sums/max(count,1)).astype('float32')
std=np.sqrt(np.maximum(squares/max(count,1)-mean.astype('float64')**2,1e-6)).astype('float32')
print('Training mean:', mean.round(4).tolist(), 'std:', std.round(4).tolist())
class PairDataset(Dataset):
    def __init__(self,frame): self.rows=list(frame.itertuples())
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        p,q,m=load_pair(self.rows[index],SIZE)
        return torch.from_numpy((p-mean[:,None,None])/std[:,None,None]),torch.from_numpy((q-mean[:,None,None])/std[:,None,None]),torch.from_numpy((m==1).astype('float32'))[None],torch.from_numpy((m!=255).astype('float32'))[None]
def block(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.ReLU(),nn.Conv2d(cout,cout,3,padding=1),nn.ReLU())
class SiameseUNet(nn.Module):
    def __init__(self):
        super().__init__(); self.e1=block(6,8); self.e2=block(8,16); self.bridge=block(32,32); self.d2=block(48,16); self.d1=block(24,8); self.head=nn.Conv2d(8,1,1)
    def encode(self,x):
        a=self.e1(x); b=self.e2(torch.nn.functional.max_pool2d(a,2)); return a,b
    def forward(self,p,q):
        a,b=self.encode(p); c,d=self.encode(q)
        z=self.bridge(torch.nn.functional.max_pool2d(torch.cat([b,d],1),2))
        z=self.d2(torch.cat([torch.nn.functional.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),torch.abs(b-d)],1))
        z=self.d1(torch.cat([torch.nn.functional.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),torch.abs(a-c)],1))
        return self.head(z)
model=SiameseUNet().to(device); optimiser=torch.optim.Adam(model.parameters(),lr=1e-3)
train_loader=DataLoader(PairDataset(train_rows),batch_size=8,shuffle=True,num_workers=0)
val_loader=DataLoader(PairDataset(val_rows),batch_size=8,shuffle=False,num_workers=0)
EPOCHS=2 if QUICK else 8
best_loss=float('inf'); best_state=None; history=[]
for epoch in range(EPOCHS):
    model.train(); total=0.; steps=0
    for p,q,target,valid in train_loader:
        p,q,target,valid=[x.to(device) for x in (p,q,target,valid)]
        optimiser.zero_grad(); logits=model(p,q)
        loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
        loss.backward(); optimiser.step(); total+=loss.item(); steps+=1
    model.eval(); val_loss=0.; val_steps=0
    with torch.no_grad():
        for p,q,target,valid in val_loader:
            p,q,target,valid=[x.to(device) for x in (p,q,target,valid)]
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(model(p,q),target,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
            val_loss+=loss.item(); val_steps+=1
    val_loss/=max(val_steps,1)
    if val_loss<best_loss: best_loss=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    history.append({'epoch':epoch+1,'train_loss':total/max(steps,1),'val_loss':val_loss}); print(history[-1])
model.load_state_dict(best_state); model.eval()
'''
EVAL='''model_counts={}; failures=[]
with torch.no_grad():
    for row in test_rows.itertuples():
        p,q,m=load_pair(row,SIZE)
        pt=torch.from_numpy((p-mean[:,None,None])/std[:,None,None])[None].to(device)
        qt=torch.from_numpy((q-mean[:,None,None])/std[:,None,None])[None].to(device)
        logits=model(pt,qt)
        logits=torch.nn.functional.interpolate(logits,size=(256,256),mode='bilinear',align_corners=False)
        prediction=logits.sigmoid()[0,0].cpu().numpy()>=.5
        _,post,mask=load_pair(row)
        counts=confusion(prediction,mask)
        model_counts[row.hazard]=model_counts.get(row.hazard,np.zeros(3))+counts
        failures.append((scores(counts)[0],row.hazard,row.chip_id,post,mask,prediction))
results=[]
for h in sorted(baseline_counts):
    bi,bf=scores(baseline_counts[h]); mi,mf=scores(model_counts[h])
    results.append({'hazard':h,'baseline_iou':bi,'baseline_f1':bf,'model_iou':mi,'model_f1':mf})
print(pd.DataFrame(results).to_string(index=False))
failure_examples=[]
for h in sorted(model_counts):
    failure_examples.append(min([f for f in failures if f[1]==h],key=lambda f:f[0]))
fig,axes=plt.subplots(len(failure_examples),3,figsize=(10,3*len(failure_examples)),squeeze=False)
for axrow,(iou,h,cid,post,mask,prediction) in zip(axes,failure_examples):
    # load_pair returned six selected bands; RGB indices are still 2,1,0.
    rgb=post[[2,1,0]].transpose(1,2,0); lo,hi=np.percentile(rgb,[2,98]); axrow[0].imshow(np.clip((rgb-lo)/max(hi-lo,1e-6),0,1))
    axrow[1].imshow(np.ma.masked_equal(mask,255),vmin=0,vmax=1,cmap='Reds'); axrow[2].imshow(prediction,vmin=0,vmax=1,cmap='Reds')
    axrow[0].set_title(h+' / IoU '+format(iou,'.3f')); axrow[1].set_title('Target'); axrow[2].set_title('Prediction')
    for ax in axrow: ax.axis('off')
plt.tight_layout(); plt.show()
METRICS={'epochs':EPOCHS,'n_train':len(train_rows),'n_val':len(val_rows),'n_test':len(test_rows),'results':results,'runtime_seconds':time.perf_counter()-STARTED,'quick':QUICK,'size':SIZE,'history':history}
print('Measured runtime seconds:',round(METRICS['runtime_seconds'],1))
if os.getenv('S2E_METRICS_FILE'):
    Path(os.environ['S2E_METRICS_FILE']).write_text(json.dumps(METRICS,indent=2))
'''
def build_and_execute(work,out,quick=False):
    metrics=work/'notebook_metrics.json';destination=work/'starter_notebook_executed.ipynb'
    if (work/'notebook_DONE').exists() and metrics.exists() and destination.exists():return
    cells=[nbformat.v4.new_markdown_cell(INTRO),nbformat.v4.new_code_cell(SETUP),
        nbformat.v4.new_markdown_cell('## Explore event geography, hazard counts and clouds'),nbformat.v4.new_code_cell(EDA),
        nbformat.v4.new_markdown_cell('## Inspect before / after / mask pairs'),nbformat.v4.new_code_cell(VIS),
        nbformat.v4.new_markdown_cell('## Spectral baselines on the test split\nUse scene-specific scale and offset before computing indices. Weak targets reuse this rule, so report the independent CEMS subset separately.'),nbformat.v4.new_code_cell(BASELINE),
        nbformat.v4.new_markdown_cell('## Train a small Siamese U-Net\nShared encoders compare both dates; absolute feature differences form skip connections. Ignore 255 in the loss. Model selection uses validation loss. QUICK uses 64-pixel inputs, at most 64 training chips, and two epochs; full mode uses 256-pixel inputs and eight epochs.'),nbformat.v4.new_code_cell(MODEL),
        nbformat.v4.new_markdown_cell('## Test metrics and one failure example per hazard\nBoth methods are evaluated on the same full-resolution test masks. Predictions from the smaller QUICK inputs are resized to the target grid.'),nbformat.v4.new_code_cell(EVAL),
        nbformat.v4.new_markdown_cell('## How to cite\nCite Sentinel-2 Disaster Change 2026, the dataset version and year. Preserve “Contains modified Copernicus Sentinel data 2026” and the per-chip CEMS activation and product credits. See LICENSES.md. Event boundaries and weak labels are research aids, not operational warnings.')]
    nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}})
    nbformat.write(nb,config.ROOT/'notebooks'/'starter_notebook.ipynb')
    env=os.environ.copy();env['S2E_DATA_DIR']=out.name;env['S2E_METRICS_FILE']=str(metrics);env['PYTHONPATH']=str(config.ROOT)
    client=NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(config.ROOT)}})
    # Launch this venv directly; no global kernel registration or filesystem writes.
    client.km=client.create_kernel_manager()
    client.km.kernel_spec.argv=[str(config.ROOT/'.venv'/'Scripts'/'python.exe'),'-m','ipykernel_launcher','-f','{connection_file}']
    client.execute(env=env)
    # Drop runtime metadata containing implementation-specific execution paths.
    for cell in nb.cells:cell.metadata.pop('execution',None)
    nbformat.write(nb,destination)
    nbformat.write(nb,config.ROOT/'notebooks'/'starter_notebook.ipynb')
    nbformat.write(nb,config.ROOT/'starter_notebook.ipynb')
    data=json.loads(metrics.read_text());assert data['runtime_seconds']<600,'CPU QUICK notebook exceeds 10 minutes'
    atomic(work/'notebook_DONE',b'complete\n')
