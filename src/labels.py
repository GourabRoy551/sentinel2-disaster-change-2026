"""Expert polygon rasterisation and offset-corrected spectral baselines."""
import numpy as np
import inspect
from rasterio.features import rasterize
from skimage.morphology import opening,remove_small_objects
def spatial_parts(observed):
    from shapely.strtree import STRtree
    parts=[];pending=[observed]
    while pending:
        geom=pending.pop()
        if geom.geom_type=='GeometryCollection' or geom.geom_type.startswith('Multi'):pending.extend(geom.geoms)
        elif not geom.is_empty:parts.append(geom)
    return parts,STRtree(parts)
def nearby_observed(parts,tree,footprint):
    from shapely.geometry import GeometryCollection
    indices=tree.query(footprint)
    return GeometryCollection([parts[int(i)] for i in indices])
def index(a,b):
    denom=a+b
    return np.divide(a-b,denom,out=np.zeros_like(a,dtype='float32'),where=np.abs(denom)>1e-6)
def spectral(pre,post,hazard,pre_scale=.0001,pre_offset=-.1,post_scale=.0001,post_offset=-.1):
    p=pre.astype('float32')*pre_scale+pre_offset;q=post.astype('float32')*post_scale+post_offset
    severity=None
    if hazard=='wildfire':
        delta=index(p[3],p[9])-index(q[3],q[9]);change=delta>=.27
        severity=np.digitize(delta,[.1,.27,.66]).astype('uint8')
    else:
        water_pre=index(p[1],p[8]);water_post=index(q[1],q[8]);change=(water_post>0)&(water_pre<=0)
    options={'max_size':19} if 'max_size' in inspect.signature(remove_small_objects).parameters else {'min_size':20}
    change=remove_small_objects(opening(change,np.ones((3,3),bool)),**options)
    return change,severity

def constrain_severity(severity,label):
    """Weak spectral severity within binary change support; unchanged=0, ignore=255."""
    result=severity.copy();result[label==0]=0;result[label==255]=255
    return result
def mask_for(pre,post,hazard,transform,extent,observed=None,scales=(.0001,-.1,.0001,-.1)):
    from .config import INVALID_SCL
    invalid=np.isin(pre[10],INVALID_SCL)|np.isin(post[10],INVALID_SCL)|(pre[:10]==0).any(0)|(post[:10]==0).any(0)
    valid_area=rasterize([(extent,1)],out_shape=(256,256),transform=transform,fill=0).astype(bool)
    baseline,severity=spectral(pre,post,hazard,*scales)
    if observed is None:label=baseline.astype('uint8')
    elif observed.is_empty:label=np.zeros((256,256),dtype='uint8')
    else:label=rasterize([(observed,1)],out_shape=(256,256),transform=transform,fill=0).astype('uint8')
    label[invalid|~valid_area]=255
    if severity is not None:severity=constrain_severity(severity,label)
    valid=label!=255;intersection=np.sum(baseline&(label==1)&valid);union=np.sum((baseline|(label==1))&valid)
    return label,severity,float(intersection/union) if union else 1.
