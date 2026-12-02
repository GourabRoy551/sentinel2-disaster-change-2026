import zipfile, json, hashlib, sys, time, os
ROOT=os.path.abspath('../..')
Z='transport/sentinel2-disaster-change-2026.zip'; P='transport/verify_v3.json'
man={}
for l in open('payload_manifest.jsonl',encoding='utf-8'):
    d=json.loads(l); man[d['path']]=d
z=zipfile.ZipFile(Z); infos=z.infolist()
st=json.load(open(P)) if os.path.exists(P) else {'i':0,'bad':[],'retried':0}
if st['i']==0:
    ref={d['path'][7:]:d for d in json.load(open(os.path.join(ROOT,'reports/readme_update/manifest_after.json'),encoding='utf-8')) if d['path'].startswith('upload/')}
    names=[i.filename for i in infos]
    exp=set(ref)-{'dataset-metadata.json'}
    print('entries',len(infos),'unique',len(set(names)),'manifest',len(man),'== expected set',set(names)==exp)
    sz=[n for n in names if n!='README.md' and man[n]['bytes']!=ref[n]['size']]
    zsz=[i.filename for i in infos if i.file_size!=man[i.filename]['bytes']]
    print('manifest size != on-disk reference size:',len(sz),' zip size != manifest:',len(zsz))
    # reference hashes from hash pass and verification sample
    hp={json.loads(l)['path']:json.loads(l)['sha256'] for l in open('reference_hashes.jsonl',encoding='utf-8')}
    print('hash-pass agreement', sum(man[k]['sha256']==v for k,v in hp.items() if k in man), 'of', sum(k in man for k in hp))
t=time.time()
while st['i']<len(infos) and time.time()-t<float(sys.argv[1] if len(sys.argv)>1 else 140):
    i=infos[st['i']]
    ok=False
    for a in range(5):
        try:
            if hashlib.sha256(z.read(i)).hexdigest()==man[i.filename]['sha256']: ok=True; break
        except Exception as e: pass
        st['retried']+=1; time.sleep(1)
    if not ok: st['bad'].append(i.filename)
    st['i']+=1
json.dump(st,open(P,'w')); print('checked',st['i'],'of',len(infos),'bad',len(st['bad']),'retried',st['retried'])
