"""Shared training/evaluation paths for ASC research overlay (no upstream edits)."""
from __future__ import annotations
import json, math, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml
from models.asc_unet import ASCUNet3D, ASCExperimentConfig, SpatialMetadata, nest_context_origin, crop_with_padding, pad_valid_mask
from models.asc_unet.research_context import LocalContextCrossAttention, center_crop, intervene, roi_slice
from models.asc_unet.losses import MaskedSegmentationLoss


def read_ids(path):
    ids=[s.strip() for s in Path(path).read_text(encoding='utf8').splitlines() if s.strip()]
    if not ids or len(set(ids))!=len(ids): raise ValueError(f'Empty or duplicate IDs: {path}')
    return ids


def read_case(root,case):
    import h5py
    with h5py.File(Path(root)/'labeled_h5'/f'{case}.h5','r') as f:
        x=torch.from_numpy(np.asarray(f['image'],dtype=np.float32))[None]
        y=torch.from_numpy(np.asarray(f['label'],dtype=np.int64))
    if x.ndim!=4 or y.shape!=x.shape[-3:]: raise ValueError(f'Bad case shape {case}')
    return x,y


def crop_pair(x,y,origin,local,context,spacing,case,ignore=255):
    l,lv=crop_with_padding(x,origin,local); ly,_=crop_with_padding(y[None],origin,local,ignore)
    lm=SpatialMetadata(case,tuple(x.shape[-3:]),tuple(origin),tuple(local),tuple(spacing))
    co=nest_context_origin(origin,local,context,16)
    c,cv=crop_with_padding(x,co,context); cy,_=crop_with_padding(y[None],co,context,ignore)
    cm=SpatialMetadata(case,tuple(x.shape[-3:]),co,tuple(context),tuple(spacing))
    return dict(local=l,target=ly[0],local_mask=lv[0],context=c,context_target=cy[0],context_mask=cv[0],lm=lm,cm=cm)


def collate(samples,device):
    return {k: ([s[k] for s in samples] if k in ('lm','cm') else torch.stack([s[k] for s in samples]).to(device)) for k in samples[0]}


class ResearchModel(nn.Module):
    def __init__(self, base, architecture='asc', heads=8, max_tokens=8192, preview_factor=2):
        super().__init__(); self.base=base; self.architecture=architecture; self.preview_factor=preview_factor
        if base.deep_supervision: raise ValueError('Research overlay requires deep supervision off')
        if base.spacing_conditioner is not None: raise ValueError('Overlay supports fixed preprocessed spacing, spacing conditioning off')
        self.cross=None
        if architecture in ('cross','cross_multi','preview'):
            levels=(3,4) if architecture=='cross_multi' else (4,)
            self.cross=LocalContextCrossAttention(base.feature_channels,levels,heads,max_tokens)

    def local(self,b): return self.base(b['local'])

    def pair(self,b,mode='true',seed=0):
        x,changed=intervene(b['context'],b['context_mask'],b['lm'],b['cm'],mode,seed)
        if self.architecture=='asc':
            o=self.base.forward_candidates(b['local'],b['lm'],[x],[b['cm']],b['local_mask'],[b['context_mask']],compute_gain=False)
            return o['local_logits'],o['candidate_logits'][0],changed
        if self.architecture not in ('cross','cross_multi','preview'): raise ValueError(self.architecture)
        lf=self.base.encoder(b['local']); local=self.base._decode(lf,b['local'].shape[-3:]); cm=b['context_mask']
        factor=self.preview_factor if self.architecture=='preview' else 1
        if factor>1:
            if any(n%factor for n in x.shape[-3:]): raise ValueError('Preview shape must divide by factor')
            # Masked average: padded voxels must not dilute valid intensity.
            m=F.avg_pool3d(cm.float(),factor,factor); x=F.avg_pool3d(x*cm,factor,factor)/m.clamp_min(1e-6); cm=m>0
        cf=self.base.encoder(x,deepest_only=False)
        cm=pad_valid_mask(cm,x.shape[0],self.base.padded_shape(x.shape[-3:]),x.device)
        lm=pad_valid_mask(b['local_mask'],x.shape[0],self.base.padded_shape(b['local'].shape[-3:]),x.device)
        fused=list(lf); fused[-1]=self.cross(lf[-1],cf,b['lm'],b['cm'],lm,cm,factor)
        return local,self.base._decode(fused,b['local'].shape[-3:]),changed

    def large(self,b):
        full=self.base(b['context']); return full,center_crop(full,b['lm'],b['cm'])

    def gain(self,b,local_logits):
        from models.asc_unet import build_candidate_descriptors
        if self.architecture!='asc' or self.base.context_gain_predictor is None: raise ValueError('Learned routing requires trained original ASC gain head')
        f=self.base.encoder(b['local'])[-1]
        desc=build_candidate_descriptors(b['lm'],[b['cm']])
        out=self.base.predict_gain(f,local_logits,b['local_mask'],desc,b['lm'])
        if isinstance(out,tuple): out=out[0]
        return out[:,0]


def build_model(variant,num_classes,architecture,local,context,checkpoint=None,init_unet=None,device='cpu',heads=8,max_tokens=8192,preview_factor=2,full_load=False):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False) if checkpoint else None
    cfg=ASCExperimentConfig.from_dict(ck['variant']) if ck and full_load and 'variant' in ck else ASCExperimentConfig.from_yaml(variant)
    # Explicit research FOV, even when an existing checkpoint was trained on a different set.
    changes={'local_shape':tuple(local)}
    if cfg.model.context.enabled: changes['context_shapes']=(tuple(context),)
    cfg=cfg.replace(model=cfg.model.replace(**changes)); cfg.validate()
    base=ASCUNet3D.from_config(cfg,num_classes)
    if init_unet:
        from models.asc_unet import initialize_from_unet_checkpoint
        initialize_from_unet_checkpoint(base,init_unet)
    model=ResearchModel(base,architecture,heads,max_tokens,preview_factor)
    if ck:
        if 'research_model' in ck:
            if full_load:
                if ck['architecture']!=architecture: raise ValueError('Checkpoint architecture mismatch')
                model.load_state_dict(ck['research_model'],strict=True)
            else:
                src={k.removeprefix('base.'):v for k,v in ck['research_model'].items() if k.startswith('base.')}
        else:
            src=ck.get('model',ck)
            if full_load: base.load_state_dict(src,strict=True)
        if not full_load:
            state=base.state_dict(); keys=[k for k in state if k.startswith(('encoder.','decoder.'))]
            if any(k not in src or src[k].shape!=state[k].shape for k in keys): raise ValueError('Incomplete backbone initialization')
            base.load_state_dict({**state,**{k:src[k] for k in keys}},strict=True)
    return model.to(device),cfg


def dice_records(pred,y,nclass,ignore=255):
    m=y!=ignore; rows=[]
    for c in range(1,nclass):
        t=(y==c)&m; p=(pred==c)&m; nt=int(t.sum()); np_=int(p.sum()); inter=int((t&p).sum())
        rows.append(dict(class_id=c,gt=nt,pred=np_,intersection=inter,legacy_dice=2*inter/max(nt+np_,1),present_dice=2*inter/(nt+np_) if nt else None,absent_fp=np_ if not nt else None))
    return rows


def gain_stats(local,context,target,valid,ignore=255,weighting='uniform'):
    from models.asc_unet.context_gain import roi_context_gain
    g=roi_context_gain(local,context,target,valid,ignore,weighting=weighting)
    a=local.argmax(1); b=context.argmax(1); m=valid[:,0].bool()&(target!=ignore)
    corrected=((a!=target)&(b==target)&m).sum((1,2,3)); harmed=((a==target)&(b!=target)&m).sum((1,2,3))
    e=-(local.float().log_softmax(1).exp()*local.float().log_softmax(1)).sum(1)
    ent=(e*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
    return dict(gain=g.gain,all_gain=g.gain_all_voxels,foreground_gain=g.gain_foreground,background_gain=g.gain_background,boundary_gain=g.gain_boundary,corrected=corrected,harmed=harmed,entropy=ent)


def dump_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
