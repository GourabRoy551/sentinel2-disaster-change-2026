"""Settings; imported before any GDAL-backed module."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for _key, _value in {
    'AWS_NO_SIGN_REQUEST':'YES','GDAL_DISABLE_READDIR_ON_OPEN':'EMPTY_DIR',
    'CPL_VSIL_CURL_ALLOWED_EXTENSIONS':'.tif,.TIF,.tiff','GDAL_HTTP_MAX_RETRY':'5',
    'GDAL_HTTP_RETRY_DELAY':'2','VSI_CACHE':'TRUE','GDAL_CACHEMAX':'512',
    'GDAL_HTTP_TIMEOUT':'60','GDAL_NUM_THREADS':'1',
    'CPL_VSIL_CURL_CACHE_SIZE':'134217728','GDAL_HTTP_MULTIRANGE':'YES',
    'GDAL_HTTP_MULTIPLEX':'YES',
    'GDAL_HTTP_MERGE_CONSECUTIVE_RANGES':'YES',
}.items():
    os.environ.setdefault(_key, _value)
os.environ['MPLCONFIGDIR'] = str(ROOT / 'cache' / 'matplotlib')
os.environ['GDAL_HTTP_USERAGENT'] = os.getenv('S2E_USER_AGENT','Sentinel2Events2026-builder/1.0 (+https://www.kaggle.com)')
os.environ['TORCH_HOME'] = str(ROOT / 'cache' / 'torch')
os.environ['IPYTHONDIR'] = str(ROOT / 'cache' / 'ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / 'cache' / 'jupyter')
os.environ['TEMP'] = os.environ['TMP'] = str(ROOT / 'work' / 'tmp')
Path(os.environ['TEMP']).mkdir(parents=True, exist_ok=True)
EVENT_START = os.getenv('EVENT_START','2026-01-01')
EVENT_END = os.getenv('EVENT_END','2026-11-30')
MAX_EVENTS = int(os.getenv('MAX_EVENTS','400'))
MAX_POS_PER_EVENT = int(os.getenv('MAX_POS_PER_EVENT','40'))
MAX_CHIPS_TOTAL = int(os.getenv('MAX_CHIPS_TOTAL','9000'))
MAX_TOTAL_GB = float(os.getenv('MAX_TOTAL_GB','15'))
MAX_INVALID_FRAC = float(os.getenv('MAX_INVALID_FRAC','0.2'))
HTTP_WORKERS = 4
WEAK_FIRST_CANDIDATES = 40
WEAK_EXTENDED_CANDIDATES = (480,)
SEED = 42
BANDS = ['B02','B03','B04','B08','B05','B06','B07','B8A','B11','B12','SCL']
BAND_MAP = {'B02':['blue','B02'],'B03':['green','B03'],'B04':['red','B04'],
 'B08':['nir','B08'],'B05':['rededge1','B05'],'B06':['rededge2','B06'],
 'B07':['rededge3','B07'],'B8A':['nir08','B8A'],'B11':['swir16','B11'],
 'B12':['swir22','B12'],'SCL':['scl','SCL']}
INVALID_SCL = [0,1,3,8,9,10]
SCENE_CANDIDATE_POLICY = 'all_acquisitions_with_tile_fallback_v3'
WINDOWS = {'flood':(-60,-3,0,12),'wildfire':(-45,-1,3,40),
 'storm':(-60,-1,0,30),'landslide':(-60,-1,0,30),'volcano':(-60,-1,0,30)}
ATTRIBUTION = 'Contains modified Copernicus Sentinel data 2026'
def decision(message):
    with (ROOT/'reports'/'decisions.md').open('a',encoding='utf-8') as f:
        f.write('\n- '+message+'\n')
