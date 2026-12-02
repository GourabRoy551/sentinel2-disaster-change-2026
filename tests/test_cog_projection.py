from src import config
import numpy as np
import rasterio
from rasterio.transform import from_origin
import pytest
from src.chips import read_band

def item_for(path,identifier,transform,shape=(128,128)):
    return {'id':identifier,'_provider':'fixture','properties':{'proj:epsg':32632},
        'assets':{config.BAND_MAP[band][0]:{'href':str(path),'proj:shape':list(shape),'proj:transform':list(transform)[:6]} for band in config.BANDS}}

def test_missing_geotiff_crs_uses_verified_stac_projection(tmp_path,monkeypatch):
    monkeypatch.setattr(config,'decision',lambda message:None)
    transform=from_origin(500000,4602560,20,20);bounds=(500000,4600000,502560,4602560)
    data=np.where(np.indices((128,128)).sum(0)%2,4,6).astype('uint8')
    results=[]
    for name,crs in [('without_crs',None),('with_crs',32632)]:
        path=tmp_path/(name+'.tif')
        with rasterio.open(path,'w',driver='GTiff',width=128,height=128,count=1,dtype='uint8',transform=transform,crs=crs) as dst:dst.write(data,1)
        results.append(read_band(item_for(path,name,transform),'SCL',bounds,32632,from_origin(500000,4602560,10,10),tmp_path/'cache'))
    assert np.array_equal(results[0],results[1])
    assert np.array_equal(results[0],data.repeat(2,axis=0).repeat(2,axis=1))

def test_missing_crs_rejects_mismatched_stac_grid(tmp_path):
    transform=from_origin(500000,4602560,20,20);path=tmp_path/'bad_grid.tif'
    with rasterio.open(path,'w',driver='GTiff',width=128,height=128,count=1,dtype='uint8',transform=transform) as dst:dst.write(np.full((128,128),4,dtype='uint8'),1)
    with pytest.raises(ValueError,match='matching STAC grid'):
        read_band(item_for(path,'bad_grid',transform,(129,128)),'SCL',(500000,4600000,502560,4602560),32632,from_origin(500000,4602560,10,10),tmp_path/'cache')
