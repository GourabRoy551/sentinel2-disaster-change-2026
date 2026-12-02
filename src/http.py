"""Four-request limit, persistent response cache, bounded exponential retries."""
import hashlib,json,os,threading,time,uuid,gzip,zlib
from urllib.parse import urlparse
import requests
from tenacity import retry,stop_after_attempt,wait_exponential,retry_if_exception_type
from .config import ROOT
LIMIT = threading.BoundedSemaphore(4)
LOCAL = threading.local()
def session():
    if not hasattr(LOCAL,'session'):
        LOCAL.session=requests.Session()
        LOCAL.session.headers['User-Agent']=os.getenv('S2E_USER_AGENT','Sentinel2Events2026-builder/1.0 (+https://www.kaggle.com)')
    return LOCAL.session
def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)
def response_bytes(response):
    """Resume bounded ranges for large public static S3 responses."""
    size=int(response.headers.get('Content-Length','0'))
    if '.s3.' not in (urlparse(response.url).hostname or '') or size<=262144 or response.headers.get('Accept-Ranges')!='bytes':
        return response.content
    url=response.url;etag=response.headers.get('ETag','');encoding=response.headers.get('Content-Encoding','')
    response.close()
    identity=urlparse(url)._replace(query='',fragment='').geturl()
    key=hashlib.sha256((identity+etag).encode()).hexdigest();folder=ROOT/'cache'/'response_parts'/key
    atomic(folder/'response.json',json.dumps({'size':size,'etag':etag,'encoding':encoding,'part_size':131072}).encode())
    chunks=[]
    for start in range(0,size,131072):
        end=min(start+131071,size-1);path=folder/f'{start:012d}.part'
        if path.exists() and path.stat().st_size==end-start+1:chunks.append(path.read_bytes());continue
        @retry(stop=stop_after_attempt(4),wait=wait_exponential(min=1,max=16),reraise=True)
        def part():
            headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
            if etag:headers['If-Range']=etag
            with session().get(url,headers=headers,stream=True,timeout=(20,30)) as result:
                result.raise_for_status()
                if result.status_code!=206:raise ValueError('Static source did not honor bounded range')
                data=result.raw.read(end-start+1,decode_content=False)
                if len(data)!=end-start+1:raise ValueError('Incomplete bounded range')
            atomic(path,data);return data
        chunks.append(part())
    data=b''.join(chunks)
    if encoding=='gzip':data=gzip.decompress(data)
    elif encoding=='deflate':data=zlib.decompress(data)
    return data
@retry(stop=stop_after_attempt(4),wait=wait_exponential(multiplier=1,min=1,max=16),
       retry=retry_if_exception_type((requests.RequestException,ValueError)),reraise=True)
def request(url,method='GET',params=None,body=None):
    key=hashlib.sha256(json.dumps([method,url,params,body],sort_keys=True).encode()).hexdigest()
    path=ROOT/'cache'/'http'/f'{key}.json'
    if path.exists(): return json.loads(path.read_text(encoding='utf-8'))
    with LIMIT:
        with session().request(method,url,params=params,json=body,stream=True,timeout=(20,90)) as response:
            response.raise_for_status()
            result=json.loads(response_bytes(response))
    atomic(path,json.dumps(result).encode())
    atomic(path.with_suffix('.request.json'),json.dumps({'method':method,'url':url,'params':params,'body':body}).encode())
    return result
def download(url,path):
    if path.exists(): return path
    key=hashlib.sha256(url.encode()).hexdigest()
    cached=ROOT/'cache'/'downloads'/key
    if cached.exists(): atomic(path,cached.read_bytes()); return path
    @retry(stop=stop_after_attempt(4),wait=wait_exponential(min=1,max=16),reraise=True)
    def run():
        with LIMIT:
            with session().get(url,stream=True,timeout=(20,120)) as r:
                r.raise_for_status();content=response_bytes(r);status=r.status_code
        atomic(cached,content)
        atomic(ROOT/'cache'/'downloads'/f'{key}.json',json.dumps({'url':url,'status':status,'size':len(content)}).encode())
        atomic(path,content)
    run()
    return path
def text_response(url):
    path=ROOT/'cache'/'pages'/(hashlib.sha256(url.encode()).hexdigest()+'.html')
    download(url,path)
    return path.read_text(encoding='utf-8',errors='replace')
