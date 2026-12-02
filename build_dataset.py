"""Public data builder. No publishing functionality."""
from src import config
import argparse,json,logging,sys,time
from src.http import atomic
def run(stage='all',quick=False,resume=False):
    from src import events_merge,stac_search,chips as chip_module,qa,splits,package,notebook,reconcile
    import geopandas as gpd
    import pandas as pd
    work=config.ROOT/('work_quick' if quick else 'work');out=config.ROOT/('upload_quick' if quick else 'upload')
    work.mkdir(exist_ok=True);out.mkdir(exist_ok=True);started=time.time()
    if not (work/'build_started.json').exists():atomic(work/'build_started.json',json.dumps({'started':started}).encode())
    logging.basicConfig(filename=config.ROOT/'logs'/('quick_build.log' if quick else 'full_build.log'),level=logging.INFO,format='%(asctime)s %(message)s')
    def announce(message):print(message,flush=True);logging.info(message)
    stages=['events','scenes','chips','labels','reconcile','qa','splits','package','notebook']
    requested=stages if stage=='all' else [stage]
    events=None;scenes=None;chips=None
    for current in requested:
        announce('Starting '+current)
        if current=='events':events=events_merge.build(work,quick)
        elif current=='scenes':
            if events is None:events=gpd.read_parquet(work/'events.parquet')
            scenes=stac_search.build(events,work)
        elif current=='chips':
            if events is None:events=gpd.read_parquet(work/'events.parquet')
            chips=chip_module.build(events,work,out,quick)
        elif current=='labels':
            if not (work/'labels_DONE').exists():raise RuntimeError('Labels are made alongside chips; run --stage chips first')
        else:
            if events is None:events=gpd.read_parquet(work/'events.parquet')
            if chips is None:chips=pd.read_parquet(work/'chips.parquet')
            if current=='reconcile':events,chips=reconcile.build(events,chips,work,out)
            if current=='qa':chips=qa.build(events,chips,work,out,quick)
            if current=='splits':events,chips=splits.assign(events,chips,work)
            if current=='package':package.build(events,chips,work,out,quick)
            if current=='notebook':notebook.build_and_execute(work,out,quick);package.build(events,chips,work,out,quick)
        announce('Completed '+current)
    if stage=='all':
        summary=package.summary(events,chips,work,out,time.time()-json.loads((work/'build_started.json').read_text())['started'])
        (config.ROOT/'reports'/('build_summary_quick.md' if quick else 'build_summary.md')).write_text(summary,encoding='utf-8')
        announce(summary)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','events','scenes','chips','labels','reconcile','qa','splits','package','notebook'],default='all')
    parser.add_argument('--quick',action='store_true');parser.add_argument('--resume',action='store_true',help='Reuse completion markers and completed chip checkpoints (also the safe default).')
    args=parser.parse_args();run(args.stage,args.quick,args.resume)
