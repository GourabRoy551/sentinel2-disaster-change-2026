"""EONET wildfire metadata; collapse repeated observations to actual start."""
from .http import request
from .config import EVENT_START,EVENT_END
def fetch():
    data=request('https://eonet.gsfc.nasa.gov/api/v3/events/geojson',params={
        'category':'wildfires','start':EVENT_START,'end':EVENT_END,'status':'all'})
    grouped={}
    for f in data.get('features',[]):
        p=f.get('properties',{});key=p.get('id');date=p.get('date','')[:10]
        if not key or not EVENT_START<=date<=EVENT_END:continue
        if key not in grouped or date<grouped[key]['properties'].get('date','')[:10]:grouped[key]=f
    return list(grouped.values())
