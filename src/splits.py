"""Deterministic event-level stratification weighted by chip counts."""
import numpy as np
import pandas as pd
from .config import SEED,ROOT,decision
from .http import atomic
def assign(events,chips,work):
    counts=chips.groupby('event_id').size();data=events.copy();data['n_chips']=data.event_id.map(counts).fillna(0).astype(int)
    positive=chips[chips.is_positive].groupby('event_id').size();data['n_pos_chips']=data.event_id.map(positive).fillna(0).astype(int)
    data['split']='excluded';rng=np.random.default_rng(SEED);names=['train','val','test'];ratios=np.array([.7,.15,.15])
    for hazard,group in data[data.n_chips>0].groupby('hazard'):
        order=group.sample(frac=1,random_state=SEED).sort_values('n_chips',ascending=False,kind='stable')
        assigned=np.zeros(3);target=ratios*order.n_chips.sum()
        for index,row in order.iterrows():
            remaining=target-assigned;which=int(np.argmax(remaining));data.loc[index,'split']=names[which];assigned[which]+=row.n_chips
    # Local moves improve global ratios while retaining every event as a unit.
    target=ratios*len(chips)
    for _ in range(1000):
        totals=np.array([data.loc[data.split==s,'n_chips'].sum() for s in names]);score=np.sum((totals-target)**2)
        best=None
        for index,row in data[data.n_chips>0].iterrows():
            old=names.index(row.split)
            for dest in range(3):
                if old==dest:continue
                test=totals.copy();test[old]-=row.n_chips;test[dest]+=row.n_chips;new=np.sum((test-target)**2)
                if new<score:score=new;best=(index,dest)
        if best is None:break
        data.loc[best[0],'split']=names[best[1]]
    chips=chips.copy();chips['split']=chips.event_id.map(data.set_index('event_id').split)
    shares=data.groupby('continent').n_chips.sum()/max(1,len(chips));eligible=shares[(shares>=.08)&(shares<=.15)]
    holdout=(eligible-.115).abs().idxmin() if len(eligible) else (shares[shares>0]-.115).abs().idxmin()
    if not len(eligible):decision(f'No continent has 8–15% of chips in {work.name}; choose {holdout} ({shares[holdout]:.1%}), closest to 11.5%.')
    chips['geo_holdout']=chips.event_id.map(data.set_index('event_id').continent).eq(holdout)
    data['geo_holdout']=data.continent.eq(holdout)
    data.to_parquet(work/'events.parquet',index=False);chips.to_parquet(work/'chips.parquet',index=False)
    atomic(work/'holdout.json',__import__('json').dumps({'continent':holdout,'chip_fraction':float(shares[holdout])}).encode())
    atomic(work/'splits_DONE',b'complete\n');return data,chips
