"""Pure module tests, runnable with or without the upstream repo."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
def load(name,rel):
    spec=importlib.util.spec_from_file_location(name,ROOT/rel);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
r=load('research_context','models/asc_unet/research_context.py');t=load('online_toy','experiments/asc_unet/online_toy.py')

def meta(origin,shape): return SimpleNamespace(crop_origin=origin,crop_shape=shape,spacing=(1.,1.,1.))

def test_intervention_and_crop():
    x=torch.arange(64**3,dtype=torch.float32).reshape(1,1,64,64,64);mask=torch.ones_like(x,dtype=torch.bool);l=[meta((16,16,16),(32,32,32))];c=[meta((0,0,0),(64,64,64))]
    for mode in ('masked','shuffle','voxel_shuffle'):
        z,frac=r.intervene(x,mask,l,c,mode,4);assert frac>0;assert torch.equal(r.center_crop(x,l,c),r.center_crop(z,l,c));assert not torch.equal(z,x)

def test_attention_gradient_and_all_invalid():
    m=r.LocalContextCrossAttention((2,4,8,16,32),(3,4),4);q=torch.rand(2,32,2,2,2,requires_grad=True);c=[None,None,None,torch.rand(2,16,8,8,8,requires_grad=True),torch.rand(2,32,4,4,4,requires_grad=True)]
    lm=torch.ones(2,1,32,32,32,dtype=torch.bool);cm=torch.ones(2,1,64,64,64,dtype=torch.bool);cm[1]=False
    z=m(q,c,[meta((16,16,16),(32,32,32))]*2,[meta((0,0,0),(64,64,64))]*2,lm,cm);assert z.shape==q.shape;assert torch.equal(z[1],q[1]);assert torch.isfinite(z).all();z.square().mean().backward();assert c[3].grad.abs().sum()>0

def test_online_pairs():
    rng=np.random.default_rng(2026)
    for k in ('ambiguous','clear'):
        for _ in range(8):
            s=t.scene(rng,k);roi=tuple(slice(o,o+32) for o in s['origin']);assert np.array_equal(s['image'][roi],s['counterfactual'][roi]);assert s['marker'].sum()>0;assert not s['marker'][roi].any();assert np.mean(s['image'][s['marker']])*np.mean(s['counterfactual'][s['marker']])<0
            if k=='ambiguous': assert np.all(s['counterfactual_label'][s['label']>0]==3-s['cls'])
            else: assert np.array_equal(s['label'],s['counterfactual_label'])
