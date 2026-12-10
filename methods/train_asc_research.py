"""Matched-budget supervised training for local/large/ASC/cross/preview controls."""
from __future__ import annotations
import argparse, random, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import yaml
from experiments.asc_unet.research_core import build_model, read_ids, read_case, crop_pair, collate, dump_json, MaskedSegmentationLoss


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base_dir',required=True); p.add_argument('--data_config',default='configs/flare/flare20.yaml')
    p.add_argument('--variant',required=True); p.add_argument('--out',required=True)
    p.add_argument('--architecture',choices=['local','large_center','large_full','asc','cross','cross_multi','preview'],default='asc')
    p.add_argument('--intervention',choices=['true','masked','shuffle','voxel_shuffle'],default='true')
    p.add_argument('--local_shape',nargs=3,type=int,default=[64,128,128]); p.add_argument('--context_shape',nargs=3,type=int,default=[96,192,192])
    p.add_argument('--steps',type=int,default=6250); p.add_argument('--batch',type=int,default=1); p.add_argument('--accumulate',type=int,default=4)
    p.add_argument('--lr',type=float,default=0.001); p.add_argument('--optimizer',choices=['adamw','sgd'],default='adamw'); p.add_argument('--weight_decay',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=2026); p.add_argument('--device',default='cuda:0'); p.add_argument('--labelnum',type=int,default=None); p.add_argument('--train_ids'); p.add_argument('--val_ids')
    p.add_argument('--checkpoint'); p.add_argument('--init_unet'); p.add_argument('--freeze_backbone',action='store_true'); p.add_argument('--flip',action='store_true'); p.add_argument('--amp',action='store_true'); p.add_argument('--deterministic',action='store_true')
    p.add_argument('--save_every',type=int,default=1250); p.add_argument('--log_every',type=int,default=50); p.add_argument('--local_weight',type=float,default=1); p.add_argument('--context_weight',type=float,default=1)
    p.add_argument('--heads',type=int,default=8); p.add_argument('--max_tokens',type=int,default=8192); p.add_argument('--preview_factor',type=int,default=2)
    return p


def main():
    a=parser().parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    if min(a.steps,a.batch,a.accumulate,a.save_every,a.log_every)<=0: raise ValueError('positive budget required')
    if a.local_weight<0 or a.context_weight<0 or a.local_weight+a.context_weight<=0: raise ValueError('invalid weights')
    if a.freeze_backbone and a.architecture in ('local','large_center','large_full'): raise ValueError('No context module to train')
    if a.freeze_backbone and not (a.checkpoint or a.init_unet): raise ValueError('Frozen backbone requires a checkpoint')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.deterministic: torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    dc=yaml.safe_load(Path(a.data_config).read_text()); n=int(dc['nclass']); spacing=dc['spacing']; ignore=dc.get('criterion',{}).get('kwargs',{}).get('ignore_index',255)
    ids=read_ids(a.train_ids or Path(a.base_dir)/'train_l.txt'); ids=ids[:a.labelnum or dc['labelnum']]
    vals=read_ids(a.val_ids or Path(a.base_dir)/'val.txt')
    if set(ids)&set(vals): raise ValueError('Patient overlap')
    m,cfg=build_model(a.variant,n,a.architecture,a.local_shape,a.context_shape,a.checkpoint,a.init_unet,a.device,a.heads,a.max_tokens,a.preview_factor)
    # Context heads unused by the alternative architecture must not be trained.
    if a.architecture!='asc':
        for name in ('context_semantic_encoder','context_fusion','context_gain_predictor'):
            mod=getattr(m.base,name,None)
            if mod is not None: mod.requires_grad_(False)
    elif m.base.context_gain_predictor is not None: m.base.context_gain_predictor.requires_grad_(False)
    if a.freeze_backbone:
        m.base.encoder.requires_grad_(False); m.base.decoder.requires_grad_(False)
    params=[p for p in m.parameters() if p.requires_grad]; opt=(torch.optim.AdamW(params,lr=a.lr,weight_decay=a.weight_decay) if a.optimizer=='adamw' else torch.optim.SGD(params,lr=a.lr,momentum=.9,weight_decay=a.weight_decay))
    criterion=MaskedSegmentationLoss(n,cfg.loss.ce_weight,cfg.loss.dice_weight,ignore)
    amp=a.amp and str(a.device).startswith('cuda'); scaler=torch.amp.GradScaler('cuda',enabled=amp)
    # Same patient/ROI schedule for all methods, independent of model random draws.
    rng=np.random.default_rng(a.seed); order=[]; draw=0; start=time.monotonic()
    dump_json(out/'manifest.json',dict(args=vars(a),train_ids=ids,val_ids=vals,spacing=spacing,optimizer_updates=a.steps,roi_draws=a.steps*a.batch*a.accumulate))
    def save(step):
        torch.save(dict(research_model=m.state_dict(),architecture=a.architecture,variant=cfg.to_dict(),num_classes=n,local_shape=a.local_shape,context_shapes=[a.context_shape],heads=a.heads,max_tokens=a.max_tokens,preview_factor=a.preview_factor,train_ids=ids,step=step),out/f'step_{step}.pth')
    m.train()
    if a.freeze_backbone: m.base.encoder.eval();m.base.decoder.eval()
    for step in range(1,a.steps+1):
        opt.zero_grad(set_to_none=True); total=0.0
        for _ in range(a.accumulate):
            samples=[]
            for _ in range(a.batch):
                if not order: order=rng.permutation(len(ids)).tolist()
                case=ids[order.pop()]; x,y=read_case(a.base_dir,case)
                if a.flip:
                    for axis in range(3):
                        if rng.integers(2): x=x.flip([axis+1]); y=y.flip([axis])
                origin=[int(rng.integers(0,s-p+1)) if s>=p else -((p-s)//2) for s,p in zip(y.shape,a.local_shape)]
                samples.append(crop_pair(x,y,origin,a.local_shape,a.context_shape,spacing,case,ignore)); draw+=1
            b=collate(samples,a.device)
            with torch.autocast(device_type='cuda' if amp else 'cpu',enabled=amp):
                if a.architecture=='local': loss=criterion(m.local(b),b['target'],b['local_mask'])
                elif a.architecture.startswith('large'):
                    full,central=m.large(b)
                    loss=criterion(full,b['context_target'],b['context_mask']) if a.architecture=='large_full' else criterion(central,b['target'],b['local_mask'])
                else:
                    local,context,_=m.pair(b,a.intervention,seed=a.seed+draw)
                    loss=(a.local_weight*criterion(local,b['target'],b['local_mask'])+a.context_weight*criterion(context,b['target'],b['local_mask']))/(a.local_weight+a.context_weight)
            if not bool(torch.isfinite(loss)): raise FloatingPointError(f'nonfinite loss at {step}')
            scaler.scale(loss/a.accumulate).backward(); total+=float(loss.detach())/a.accumulate
        # Polynomial schedule over optimizer updates, not epochs or micro-batches.
        for group in opt.param_groups: group['lr']=a.lr*(1-(step-1)/a.steps)**.9
        scaler.step(opt); scaler.update()
        if step==1 or step%a.log_every==0:
            with (out/'train.jsonl').open('a') as f: f.write(__import__('json').dumps(dict(step=step,loss=total,lr=opt.param_groups[0]['lr'],elapsed_s=time.monotonic()-start,roi_draws=draw))+'\n')
        if step%a.save_every==0 or step==a.steps: save(step)
    print(f'Completed {a.steps} requested updates; checkpoints in {out}')

if __name__=='__main__': main()
