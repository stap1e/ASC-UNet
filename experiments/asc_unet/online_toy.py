"""Online counterfactual toy generator: marker always within the acquired crop.
Standalone NumPy generator; training runner below uses the same research model.
"""
from __future__ import annotations
import numpy as np


def scene(rng, kind='ambiguous', distance=4, radius=3, local_shape=(32,32,32), context_shape=(64,64,64)):
    local_shape=np.array(local_shape); context_shape=np.array(context_shape)
    origin=(context_shape-local_shape)//2
    if np.any(origin<0): raise ValueError('context smaller than local')
    if distance<0 or radius<1: raise ValueError('invalid marker distance/radius')
    options=[(ax,sign) for ax in range(3) for sign in [-1,1] if (origin[ax] if sign<0 else context_shape[ax]-origin[ax]-local_shape[ax])>=distance+2*radius+1]
    if not options: raise ValueError('Requested marker cannot fit in context; increase FOV')
    axis,sign=options[int(rng.integers(len(options)))]; cls=int(rng.integers(1,3))
    x=rng.normal(0,.15,tuple(context_shape)).astype(np.float32); y=np.zeros(tuple(context_shape),np.int64)
    grid=np.ogrid[tuple(slice(0,int(n)) for n in context_shape)]
    center=origin+local_shape//2+rng.integers(-2,3,3); rad=rng.uniform(6,8,3)
    obj=sum(((g-c)/r)**2 for g,c,r in zip(grid,center,rad))<=1
    if kind not in ('ambiguous','clear'): raise ValueError(kind)
    contrast=rng.uniform(1.6,2.4) if kind=='ambiguous' else rng.uniform(*( (2.8,3.2) if cls==1 else (.6,1.0)))
    x[obj]+=contrast; y[obj]=cls
    marker_center=center.copy(); marker_center[axis]=origin[axis]-distance-radius-1 if sign<0 else origin[axis]+local_shape[axis]+distance+radius
    marker=sum((g-c)**2 for g,c in zip(grid,marker_center))<=radius**2
    roi=tuple(slice(int(o),int(o+n)) for o,n in zip(origin,local_shape))
    if marker[roi].any() or not marker.any(): raise AssertionError('marker leak/missing')
    if not obj[roi].sum()==obj.sum(): raise AssertionError('object leak')
    amplitude=3.0 if cls==1 else -3.0
    x[marker]+=amplitude
    # Ambiguous: sign determines label. Clear: sign is independent of label.
    if kind=='clear' and rng.integers(2): x[marker]-=2*amplitude
    cf=x.copy(); cf[marker]-=2*(3.0 if float(np.mean(x[marker]))>0 else -3.0)
    cf_y=y.copy()
    if kind=='ambiguous': cf_y[obj]=3-cls
    assert np.array_equal(x[roi],cf[roi])
    return dict(image=x,label=y,counterfactual=cf,counterfactual_label=cf_y,origin=tuple(map(int,origin)),marker=marker,kind=kind,cls=cls)
