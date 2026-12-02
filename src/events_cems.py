"""Public CEMS discovery and product provenance, without source imagery."""
import json,re,zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
from .config import ROOT,EVENT_START,EVENT_END,decision
from .http import request,text_response,download,atomic
BASE='https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/'
def discover_schema():
    page=text_response('https://mapping.emergency.copernicus.eu/api/redoc/')
    match=re.search(r'spec-url=[\"\x27]([^\"\x27]+)',page)
    if match:
        schema=request(urljoin('https://mapping.emergency.copernicus.eu',match[1]),params={'format':'json'})
        atomic(ROOT/'cache'/'cems_openapi.json',json.dumps(schema).encode())
        return schema
def detail(code):
    data=request(BASE+'public-activations/',params={'code':code})
    return data.get('results',[data])[0]
def fetch():
    try:discover_schema()
    except Exception as e:decision('CEMS OpenAPI discovery unavailable: '+type(e).__name__+'. Use the extended endpoint verified against live responses and official API documentation.')
    url=BASE+'public-activations-info/?limit=500&offset=0'; records=[]
    while url:
        data=request(url); records.extend(data.get('results',[]));url=data.get('next')
    records=[r for r in records if EVENT_START<=str(r.get('eventTime',''))[:10]<=EVENT_END]
    def safe(r):
        try:return detail(r['code'])
        except Exception as e:
            decision(r['code']+' extended metadata failed: '+type(e).__name__)
            return r
    with ThreadPoolExecutor(max_workers=4) as pool:return list(pool.map(safe,records))
def vectors(record):
    """Keep only observed polygon layers; never hydrography or modelled extent."""
    import geopandas as gpd
    from shapely import wkt,make_valid
    from shapely.geometry import GeometryCollection
    manifest=ROOT/'raw'/'cems'/record['code']/'labels.json'
    if manifest.exists():
        cached=json.loads(manifest.read_text())
        names={a['number']:a.get('name','') for a in record.get('aois',[])}
        for label in cached:
            label.setdefault('aoi_name',names.get(label['aoi'],''));label.setdefault('activation_code',record['code'])
        return cached
    results=[]
    for aoi in record.get('aois',[]):
        products=[p for p in aoi.get('products',[]) if p.get('type') in ('DEL','GRA') and p.get('feasible') and (p.get('downloadPath') or any(l.get('json') for l in p.get('layers',[])))]
        products.sort(key=lambda p:(p.get('monitoringNumber',0),p.get('version',{}).get('number',0)),reverse=True)
        for product in products:
            folder=ROOT/'raw'/'cems'/record['code']/f"AOI{aoi['number']:02d}"
            path=folder/(str(product['id'])+'.zip')
            try:
                selected=[]
                for layer in product.get('layers',[]):
                    if 'observedeventa' not in layer.get('name','').lower() or not layer.get('json'):continue
                    try:
                        data=request(layer['json'])
                        if data.get('type')!='FeatureCollection':continue
                        target=folder/(str(product['id'])+'_observed.geojson')
                        atomic(target,json.dumps(data).encode());selected.append(target)
                    except Exception:continue
                if not selected:
                    download(product['downloadPath'],path)
                    with zipfile.ZipFile(path) as archive:
                        # Extract vector components only, with zip-slip protection.
                        for member in archive.infolist():
                            target=(folder/member.filename).resolve()
                            if folder.resolve() not in target.parents:continue
                            if target.suffix.lower() not in ('.shp','.shx','.dbf','.prj','.cpg','.geojson','.gpkg'):continue
                            if not target.exists():atomic(target,archive.read(member))
                            if 'observedeventa' in target.name.lower() and target.suffix.lower() in ('.shp','.geojson','.gpkg'):selected.append(target)
                geoms=[]
                for layer in selected:
                    frame=gpd.read_file(layer).to_crs(4326)
                    if 'earthquake' in str(record.get('category','')).lower():
                        descriptions=frame.drop(columns='geometry').astype(str).agg(' '.join,axis=1).str.lower()
                        frame=frame[descriptions.str.contains('landslide|ground deformation|surface rupture|liquefaction',regex=True)]
                    for geom in frame.geometry:
                        if geom is not None and not geom.is_empty and geom.geom_type in ('Polygon','MultiPolygon'):geoms.append(make_valid(geom))
                if not geoms:continue
                images=[i for i in product.get('images',[]) if i.get('new') and i.get('acquisitionTime')]
                if not images:continue
                # Each AOI uses one mapped product and its image, never a union across dates.
                image=sorted(images,key=lambda i:i['acquisitionTime'])[-1]
                results.append({'activation_code':record['code'],'aoi_name':aoi.get('name',''),'aoi':aoi['number'],'extent':aoi['extent'],
                    'geometry':GeometryCollection(geoms).wkt,
                    'product_id':str(product['id']),'product_type':product['type'],
                    'post_date':image['acquisitionTime'][:10],'sensor':image.get('sensorName',''),
                    'download_url':product.get('downloadPath','')})
                break
            except Exception as e:decision(record['code']+' product '+str(product['id'])+' unavailable: '+type(e).__name__)
    atomic(manifest,json.dumps(results).encode())
    return results
