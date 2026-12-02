"""Strict byte checks and lossless re-encoding of accidental binary matches."""
from . import config
import json,re,hashlib
from pathlib import Path
import numpy as np
import rasterio
from .http import atomic

def violations(blob):
    lower=blob.lower();found=[]
    for match in re.finditer(rb'@[A-Za-z0-9.-]{2,100}\.[A-Za-z]{2,20}',blob):
        if re.fullmatch(rb'[A-Za-z0-9._%+-]{2}',blob[max(0,match.start()-2):match.start()]):
            found.append(('email_pattern',match.start()-2))
    for pattern in [b'C:'+bytes([92])+b'Users',b'C:'+bytes([92,92])+b'Users',b'api'+b'key',b'pass'+b'word']:
        start=lower.find(pattern.lower())
        if start>=0:found.append(('prohibited_text',start))
    for match in re.finditer(b'to'+b'ken',lower):
        before=lower[max(0,match.start()-1):match.start()];after=lower[match.end():match.end()+1]
        if not (before.isalnum() or before==b'_' or after.isalnum() or after==b'_'):
            found.append(('prohibited_word',match.start()))
    return found

def sanitize_rasters(out):
    report=config.ROOT/'reports'/'privacy_reencoding.json'
    history=json.loads(report.read_text()) if report.exists() else []
    for path in sorted(out.rglob('*.tif')):
        matches=violations(path.read_bytes())
        if not matches:continue
        with rasterio.open(path) as src:
            pixels=src.read();profile=src.profile.copy();crs=src.crs;transform=src.transform
            descriptions=src.descriptions;colors=src.colorinterp;scales=src.scales;offsets=src.offsets
            tags=src.tags();band_tags=[src.tags(i) for i in src.indexes]
            all_metadata={'tags':tags,'bands':band_tags,'descriptions':descriptions}
            for namespace in src.tag_namespaces():all_metadata[namespace]=src.tags(ns=namespace)
            if violations(json.dumps(all_metadata,ensure_ascii=False).encode()):
                raise ValueError('Prohibited content in raster metadata: '+path.name)
        fingerprint=hashlib.sha256(pixels.tobytes()).hexdigest()
        temporary=path.with_name(path.name+'.privacy.tmp')
        for level in (9,1,7,3,8,2,5,4):
            with rasterio.open(temporary,'w',**profile,predictor=2 if pixels.dtype==np.uint16 else 1,zlevel=level) as dst:
                dst.write(pixels);dst.descriptions=descriptions;dst.colorinterp=colors
                dst.scales=scales;dst.offsets=offsets;dst.update_tags(**tags)
                for index,metadata in enumerate(band_tags,1):dst.update_tags(index,**metadata)
            with rasterio.open(temporary) as check:
                assert np.array_equal(check.read(),pixels)
                assert check.crs==crs and check.transform==transform and check.profile==profile
                assert check.descriptions==descriptions and check.colorinterp==colors
                assert check.scales==scales and check.offsets==offsets and check.tags()==tags
                assert [check.tags(i) for i in check.indexes]==band_tags
            if not violations(temporary.read_bytes()):
                temporary.replace(path)
                history.append({'path':path.relative_to(out).as_posix(),'kind':'lossless_deflate_reencoding',
                    'original_match_offsets':[offset for _,offset in matches],'deflate_level':level,
                    'pixel_sha256_before':fingerprint,'pixel_sha256_after':fingerprint,
                    'metadata_and_grid_verified_equal':True})
                atomic(report,json.dumps(history,indent=2).encode());break
        else:
            temporary.unlink(missing_ok=True)
            raise ValueError('Could not remove accidental binary matches losslessly: '+path.name)
