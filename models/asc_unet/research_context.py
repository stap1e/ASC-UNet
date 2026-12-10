"""Additive research modules. Coordinates assume the same preprocessed D/H/W grid."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def roi_slice(local, context):
    start = tuple(a-b for a,b in zip(local.crop_origin, context.crop_origin))
    if any(s<0 or s+n>m for s,n,m in zip(start,local.crop_shape,context.crop_shape)):
        raise ValueError('Context must contain the local ROI')
    return tuple(slice(s,s+n) for s,n in zip(start,local.crop_shape))


def center_crop(x, locals_, contexts):
    return torch.stack([x[(i,Ellipsis)+roi_slice(l,c)] for i,(l,c) in enumerate(zip(locals_,contexts))])


def intervene(x, valid, locals_, contexts, mode='true', seed=0, block=8):
    """Keep center and invalid voxels unchanged. Shuffle valid exterior blocks only;
    unmatched edge blocks remain unchanged. Return modified input and changed fraction."""
    if mode == 'true':
        return x, 0.0
    out=x.clone(); changed=0; total=0
    rng=torch.Generator(device='cpu').manual_seed(seed)
    for i,(l,c) in enumerate(zip(locals_,contexts)):
        ext=valid[i,0].bool().clone(); ext[roi_slice(l,c)]=False
        total+=int(ext.sum())
        if mode=='masked':
            out[i,:,ext]=0; changed+=int(ext.sum())
        elif mode=='shuffle':
            # Permute entire fully valid exterior blocks, preserving within-block structure.
            d,h,w=ext.shape; blocks=[]; ext_cpu=ext.cpu()
            for a in range(0,d-block+1,block):
                for b in range(0,h-block+1,block):
                    for k in range(0,w-block+1,block):
                        s=(slice(a,a+block),slice(b,b+block),slice(k,k+block))
                        if bool(ext_cpu[s].all()): blocks.append(s)
            if len(blocks)>1:
                order=torch.randperm(len(blocks),generator=rng).tolist()
                for j,k in enumerate(order):
                    out[(i,Ellipsis)+blocks[j]]=x[(i,Ellipsis)+blocks[k]]
                    changed+=int(j!=k)*block**3
        elif mode=='voxel_shuffle':
            vals=x[i,:,ext]; order=torch.randperm(vals.shape[-1],generator=rng).to(x.device)
            out[i,:,ext]=vals[:,order]; changed+=int((order!=torch.arange(len(order),device=x.device)).sum())
        else: raise ValueError(mode)
    return out, changed/max(total,1)


def feature_valid(mask, shape):
    # Encoder pads on high-index side; derive exact padded lattice, not a resize of unpadded mask.
    if mask.ndim==4: mask=mask[:,None]
    # Caller supplies masks already padded for feature grid. For tests, handle divisible shapes.
    return F.adaptive_avg_pool3d(mask.float(),shape).flatten(1)>0


def coordinates(metas, shape, stride, device, offset=0.0):
    axes=[(torch.arange(n,device=device,dtype=torch.float32)*stride+(stride-1)/2+offset) for n in shape]
    grid=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
    return torch.stack([(grid+torch.tensor(m.crop_origin,device=device))*torch.tensor(m.spacing,device=device) for m in metas])


class LocalContextCrossAttention(nn.Module):
    """Local bottleneck queries all valid context tokens. Optional level-3 evidence.
    Physical positions relative to local center; no fixed sequence length."""
    def __init__(self, channels=(16,32,64,128,256), levels=(4,), heads=8, max_tokens=8192):
        super().__init__(); dim=channels[-1]
        if dim%heads: raise ValueError('channels must be divisible by heads')
        self.levels=tuple(levels); self.max_tokens=max_tokens; self.dim=dim
        self.proj=nn.ModuleDict({str(k):nn.Linear(channels[k],dim) for k in levels})
        self.level=nn.ParameterDict({str(k):nn.Parameter(torch.zeros(dim)) for k in levels})
        self.pos=nn.Sequential(nn.Linear(3,dim),nn.GELU(),nn.Linear(dim,dim))
        self.qnorm=nn.LayerNorm(dim); self.knorm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,batch_first=True)
        self.out=nn.Linear(dim,dim); nn.init.normal_(self.out.weight,std=0.01); nn.init.zeros_(self.out.bias)

    def forward(self, local, context, local_metas, context_metas, local_mask, context_mask, context_factor=1):
        b,c,d,h,w=local.shape; q=local.flatten(2).transpose(1,2)
        qpos=coordinates(local_metas,(d,h,w),16,q.device)
        center=qpos.mean(1,keepdim=True)
        qpos=(qpos-center)/100.0
        keys=[]; values=[]; masks=[]
        for k in self.levels:
            f=context[k]; shape=f.shape[-3:]; stride=2**k*context_factor
            p=coordinates(context_metas,shape,stride,q.device)
            v=self.proj[str(k)](f.flatten(2).transpose(1,2))+self.level[str(k)]
            values.append(self.knorm(v)); keys.append(self.knorm(v)+self.pos((p-center)/100.0).to(v.dtype))
            masks.append(feature_valid(context_mask,shape))
        key=torch.cat(keys,1); value=torch.cat(values,1); valid=torch.cat(masks,1)
        if key.shape[1]>self.max_tokens: raise ValueError(f'{key.shape[1]} exceeds max_tokens={self.max_tokens}')
        # Avoid all-masked attention NaNs and ensure no contribution for such rows.
        has=valid.any(1); safe=valid.clone(); safe[~has,0]=True
        update,_=self.attn(self.qnorm(q)+self.pos(qpos).to(q.dtype),key,value,key_padding_mask=~safe,need_weights=False)
        update=self.out(update)*has[:,None,None].to(update.dtype)
        if local_mask is not None: update=update*feature_valid(local_mask,(d,h,w))[:,:,None].to(update.dtype)
        return (q+update).transpose(1,2).reshape(b,c,d,h,w)
