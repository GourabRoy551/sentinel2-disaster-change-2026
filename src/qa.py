"""Alignment, mask, radiometry, timestamps, summaries and contact sheets."""
from . import config
import json
import numpy as np
import pandas as pd
import rasterio
from PIL import Image,ImageOps,ImageDraw
from .http import atomic
def check_one(row,out):
    with rasterio.open(out/row['pre_path']) as p,rasterio.open(out/row['post_path']) as q,rasterio.open(out/row['mask_path']) as m:
        assert p.shape==q.shape==m.shape==(256,256)
        assert p.crs==q.crs==m.crs and p.transform==q.transform==m.transform
        assert p.count==q.count==11 and m.count==1
        assert set(p.dtypes)==set(q.dtypes)=={'uint16'} and m.dtypes==('uint8',)
        mask=m.read(1);assert set(np.unique(mask))<={0,1,255}
        if row.get('severity_path'):
            with rasterio.open(out/row['severity_path']) as severity:
                values=severity.read(1)
                assert severity.shape==m.shape and severity.crs==m.crs and severity.transform==m.transform
                assert set(np.unique(values))<={0,1,2,3,255}
                assert (values[mask==0]==0).all() and (values[mask==255]==255).all()
                assert (mask[values==3]==1).all()
        assert (mask==255).mean()<=.4
        for src in (p,q):
            a=src.read();assert a.any();valid=mask!=255
            assert 100<=np.median(a[2][valid])<=6000
        assert p.descriptions==tuple(config.BANDS)
def build(events,chips,work,out,quick=False):
    for row in chips.to_dict('records'):check_one(row,out)
    start=events.set_index('event_id').event_start
    for row in chips.to_dict('records'):
        assert row['pre_date']<start[row['event_id']]
        assert row['post_date']>=start[row['event_id']]
    assert not chips.duplicated(['epsg','bounds_left','bounds_top']).any()
    from .reconcile import quality_flags
    chips=quality_flags(chips);suspect=set(chips.loc[chips.is_suspect,'event_id'])
    chips.to_parquet(work/'chips.parquet',index=False)
    summary=chips.groupby('hazard').agg(chips=('chip_id','size'),mean_change_frac=('change_frac','mean'),mean_baseline_iou=('baseline_iou_vs_label','mean'))
    report='# Quality report\n\nAll retained image pairs pass shape, alignment, data type, mask, radiometry and date checks.\n\n'+summary.to_string()+'\n\nSuspect events (mean baseline IoU below 0.05): '+str(len(suspect))+'\n'
    report+='\nWeak labels are derived from the spectral baseline, so their baseline IoU is circular and is not independent validation.\n'
    (config.ROOT/'reports'/('qa_report_quick.md' if quick else 'qa_report.md')).write_text(report,encoding='utf-8')
    for hazard,group in chips.groupby('hazard'):
        sample=group.sample(min(36,len(group)),random_state=config.SEED);sheet=Image.new('RGB',(768*3,256*12),'white')
        for i,row in enumerate(sample.to_dict('records')):
            with Image.open(out/row['preview_path']) as im:sheet.paste(im,(i%3*768,i//3*256))
        sheet.save(config.ROOT/'reports'/f"contact_sheet_{'quick_' if quick else ''}{hazard}.jpg",quality=85)
    if not quick:
        cover=Image.new('RGB',(1200,600),'#eeeeee');draw=ImageDraw.Draw(cover)
        for col,h in enumerate(('flood','wildfire')):
            pool=chips[(chips.hazard==h)&chips.is_positive&chips.label_source.eq('cems')
                &chips.change_frac.between(.03,.7)&chips.ignore_frac.lt(.1)]
            if len(pool)<3:pool=chips[(chips.hazard==h)&chips.is_positive]
            pool=pool.assign(cover_score=pool.change_frac*pool.baseline_iou_vs_label.clip(lower=.05)).sort_values('cover_score',ascending=False)
            sample=pool.drop_duplicates('event_id').head(3)
            if len(sample)<3:sample=pool.head(3)
            for row,chip in enumerate(sample.to_dict('records')):
                with Image.open(out/chip['preview_path']) as im:
                    pair=im.crop((0,0,512,256));pair=ImageOps.fit(pair,(600,200));cover.paste(pair,(col*600,row*200))
                draw.text((col*600+8,row*200+8),h+' | before / after',fill='white',stroke_fill='black',stroke_width=1)
        cover.save(config.ROOT/'reports'/'cover.png')
    atomic(work/'qa_DONE',b'complete\n');return chips
