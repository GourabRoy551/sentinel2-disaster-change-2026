"""Monthly, paginated GDACS collection; actual polygon endpoint from response."""
import calendar
from concurrent.futures import ThreadPoolExecutor
from .config import EVENT_START,EVENT_END,decision
from .http import request
BASE='https://www.gdacs.org/gdacsapi/api/'
def fetch():
    records={}
    for month in range(1,12):
        start=f'2026-{month:02d}-01';end=f'2026-{month:02d}-{calendar.monthrange(2026,month)[1]}'
        if end<EVENT_START or start>EVENT_END:continue
        for page in range(1,200):
            data=request(BASE+'events/geteventlist/SEARCH',params={'eventlist':'FL;WF;TC;VO',
                'fromdate':max(start,EVENT_START),'todate':min(end,EVENT_END),
                'alertlevel':'green;orange;red','pageSize':100,'pageNumber':page})
            rows=data.get('features',[]);new=0
            for row in rows:
                p=row['properties'];key=(p['eventtype'],str(p['eventid']))
                if key not in records:records[key]=row;new+=1
            if len(rows)<100 or new==0:break
    def geometry(row):
        p=row['properties']
        if not EVENT_START<=p.get('fromdate','')[:10]<=EVENT_END:return None
        if p.get('eventtype')=='TC':return None # only CEMS-mapped storms qualify
        url=p.get('url',{}).get('geometry')
        if url:
            try:row['affected_geometry']=request(url)
            except Exception as e:row['geometry_error']=type(e).__name__
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:return [r for r in pool.map(geometry,records.values()) if r]
