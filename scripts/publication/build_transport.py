"""Resumable, order-independent transport zip builder. upload/ is read-only. Files whose reads are
unstable on the FUSE mount are skipped and retried on later passes; every stored entry was read twice
with full size and identical SHA-256."""
import os, sys, json, time, zipfile, hashlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
UP = os.path.join(ROOT, 'upload'); KP = os.path.join(ROOT, 'reports', 'kaggle_publish')
ZIP = os.path.join(KP, 'transport', 'sentinel2-disaster-change-2026.zip')
DONE = os.path.join(KP, 'transport', 'done_v3.json')
MAN = os.path.join(KP, 'payload_manifest.jsonl')
EXCLUDE = {'README.md', 'dataset-metadata.json'}
STORE = ('.tif', '.jpg', '.zip', '.parquet', '.png')
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 140

def items():
    out = [('README.md', os.path.join(KP, 'staging', 'README.md'))]
    for r, d, fs in os.walk(UP):
        d.sort()
        for f in sorted(fs):
            rel = os.path.relpath(os.path.join(r, f), UP).replace(os.sep, '/')
            if rel not in EXCLUDE:
                out.append((rel, os.path.join(r, f)))
    return out

def read_once(path, size):
    with open(path, 'rb', buffering=0) as f:
        parts, n = [], 0
        while n < size:
            b = f.read(min(1 << 20, size - n))
            if not b: break
            parts.append(b); n += len(b)
        extra = f.read(1)
    return b''.join(parts), bool(extra)

def stable_read(path):
    for _ in range(3):
        size = os.path.getsize(path)
        a, ea = read_once(path, size); b, eb = read_once(path, size)
        if len(a) == size == len(b) and not ea and not eb:
            ha = hashlib.sha256(a).hexdigest()
            if ha == hashlib.sha256(b).hexdigest():
                return a, ha
        time.sleep(0.3)
    return None, None

its = items()
done = set(json.load(open(DONE))) if os.path.exists(DONE) else set()
todo = [x for x in its if x[0] not in done]
t0 = time.time(); added = skipped = 0
with zipfile.ZipFile(ZIP, 'a', allowZip64=True) as z, open(MAN, 'a', encoding='utf-8') as man:
    present = set(z.namelist())
    for rel, src in todo:
        if time.time() - t0 > budget: break
        if rel in present: raise SystemExit('entry already present but not in done list: ' + rel)
        data, h = stable_read(src)
        if data is None:
            skipped += 1; continue
        zi = zipfile.ZipInfo(rel, date_time=time.localtime(os.path.getmtime(src))[:6])
        zi.compress_type = zipfile.ZIP_STORED if rel.lower().endswith(STORE) else zipfile.ZIP_DEFLATED
        zi.external_attr = 0o644 << 16
        z.writestr(zi, data)
        man.write(json.dumps({'path': rel, 'bytes': len(data), 'sha256': h}) + '\n')
        done.add(rel); added += 1
json.dump(sorted(done), open(DONE, 'w'))
print('added', added, 'skipped', skipped, 'done', len(done), 'of', len(its), round(time.time() - t0), 's', os.path.getsize(ZIP))
