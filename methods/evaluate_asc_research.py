"""Independent, streaming volume evaluation of fixed and matched-budget single-candidate policies."""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import yaml
from experiments.asc_unet.research_core import build_model, read_ids, read_case, crop_pair, collate, dice_records, gain_stats, dump_json
from models.asc_unet.inference import window_origins


def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def choose(scores,fraction,positive_only=False):
    n=len(scores); k=min(n,max(0,int(math.floor(n*fraction+1e-9))))
    ranked=sorted(range(n),key=lambda i:(-float(scores[i]),i))
    return set(i for i in ranked[:k] if not positive_only or scores[i]>0)


def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base_dir',required=True);p.add_argument('--data_config',default='configs/flare/flare20.yaml');p.add_argument('--variant',default='configs/asc_unet/M3_gated_context.yaml');p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True)
    p.add_argument('--architecture',choices=['local','large_center','large_full','asc','cross','cross_multi','preview'],default=None);p.add_argument('--local_shape',nargs=3,type=int);p.add_argument('--context_shape',nargs=3,type=int)
    p.add_argument('--policies',nargs='+',choices=['local','large','fixed','masked','shuffle','voxel_shuffle','random','entropy','learned','oracle'],default=['local','fixed']);p.add_argument('--budgets',nargs='+',type=float,default=[.25,.5,.75,1]);p.add_argument('--weighting',choices=['uniform','class_balanced'],default=None);p.add_argument('--case_ids');p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=2026);p.add_argument('--export_gains',action='store_true');p.add_argument('--max_cases',type=int);return p


@torch.inference_mode()
def main():
    a=parser().parse_args(); out=Path(a.out);out.mkdir(parents=True,exist_ok=False);ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    arch=a.architecture or ck.get('architecture','asc' if ck.get('variant',{}).get('model',{}).get('context',{}).get('enabled') else 'local')
    local=tuple(a.local_shape or ck['local_shape']); contexts=ck.get('context_shapes') or [local];context=tuple(a.context_shape or contexts[0]);
    if any(not 0<=v<=1 for v in a.budgets): raise ValueError('Budgets must be fractions in [0,1]')
    dc=yaml.safe_load(Path(a.data_config).read_text()); spacing=dc['spacing']; n=int(dc['nclass']);ignore=dc.get('criterion',{}).get('kwargs',{}).get('ignore_index',255)
    model,cfg=build_model(a.variant,n,arch,local,context,a.checkpoint,device=a.device,heads=ck.get('heads',8),max_tokens=ck.get('max_tokens',8192),preview_factor=ck.get('preview_factor',2),full_load=True);model.eval(); del ck
    weighting=a.weighting or cfg.loss.gain_target_weighting
    ids=read_ids(a.case_ids or Path(a.base_dir)/'val.txt');ids=ids[:a.max_cases] if a.max_cases else ids
    if arch in ('local','large_center','large_full') and (set(a.policies)-{'local','large'} or a.export_gains): raise ValueError('Context policies require a context model')
    if 'learned' in a.policies and (arch!='asc' or model.base.context_gain_predictor is None): raise ValueError('No learned gain head in checkpoint')
    if 'learned' in a.policies and weighting!=cfg.loss.gain_target_weighting: raise ValueError('Learned and measured gain weighting must agree')
    records=[]; windows=[]; rng=np.random.default_rng(a.seed)
    for case in ids:
        x,y=read_case(a.base_dir,case); dims=tuple(y.shape); padded=tuple(max(s,p) for s,p in zip(dims,local));before=tuple((s-d)//2 for s,d in zip(padded,dims)); origins=window_origins(padded,local)
        def batch(i):
            origin=tuple(o-b for o,b in zip(origins[i],before));return collate([crop_pair(x,y,origin,local,context,spacing,case,ignore)],a.device)
        needs_scan=a.export_gains or bool(set(a.policies)&{'oracle','entropy','learned'}); scores={p:[] for p in ('oracle','entropy','learned')};scan_s=0.
        if needs_scan:
            sync(a.device);start=time.monotonic()
            for i in range(len(origins)):
                b=batch(i); z=model.local(b); p=z.float().softmax(1); mask=b['local_mask'][:,0].bool();e=-(p*p.clamp_min(1e-8).log()).sum(1);entropy=float((e*mask).sum()/mask.sum().clamp_min(1));scores['entropy'].append(entropy)
                row=dict(case_id=case,window=i,origin=str(b['lm'][0].crop_origin),entropy=entropy,context_valid_fraction=float(b['context_mask'].float().mean()),local_valid_fraction=float(b['local_mask'].float().mean()))
                if 'learned' in a.policies: g=float(model.gain(b,z)[0]);scores['learned'].append(g);row['predicted_gain']=g
                if a.export_gains or 'oracle' in a.policies:
                    l,c,_=model.pair(b);g=gain_stats(l,c,b['target'],b['local_mask'],ignore,weighting);row.update({k:float(v[0]) for k,v in g.items() if k!='entropy'});scores['oracle'].append(row['gain'])
                windows.append(row)
            sync(a.device);scan_s=time.monotonic()-start
        scores['random']=rng.random(len(origins)).tolist()
        for policy in a.policies:
            fractions=a.budgets if policy in ('random','entropy','learned','oracle') else [None]
            for fraction in fractions:
                selected=choose(scores[policy],fraction) if fraction is not None else (set(range(len(origins))) if policy in ('fixed','masked','shuffle','voxel_shuffle') else set())
                score=torch.zeros((n,*dims),dtype=torch.float32);count=torch.zeros(dims,dtype=torch.float32);sync(a.device);start=time.monotonic();changed=[]
                for i,o in enumerate(origins):
                    b=batch(i)
                    if policy=='large': _,z=model.large(b)
                    elif i in selected: _,z,rate=model.pair(b,policy if policy in ('masked','shuffle','voxel_shuffle') else 'true',seed=a.seed+i);changed.append(rate)
                    else: z=model.local(b)
                    probs=z.float().softmax(1)[0].cpu();origin=b['lm'][0].crop_origin
                    lo=[max(v,0) for v in origin];hi=[min(v+p,d) for v,p,d in zip(origin,local,dims)]
                    dst=tuple(slice(l,h) for l,h in zip(lo,hi));src=tuple(slice(l-v,h-v) for l,h,v in zip(lo,hi,origin));score[(slice(None),)+dst]+=probs[(slice(None),)+src];count[dst]+=1
                sync(a.device);seconds=time.monotonic()-start
                if not bool((count>0).all()):raise RuntimeError('Uncovered voxels')
                # Class argmax invariant to dividing all classes by the same positive count.
                pred=score.argmax(0);rows=dice_records(pred,y,n,ignore);del score,count,pred
                legacy=float(np.mean([r['legacy_dice'] for r in rows])); present=[r['present_dice'] for r in rows if r['present_dice'] is not None]
                record=dict(case_id=case,policy=policy,budget=fraction,legacy_dice=legacy,present_dice=float(np.mean(present)) if present else None,absent_fp=sum(r['absent_fp'] or 0 for r in rows),windows=len(origins),context_count=len(selected),large_forward_count=len(origins) if policy=='large' else 0,context_rate=len(selected)/len(origins),replay_seconds=seconds,analysis_scan_seconds=scan_s if fraction is not None else 0,changed_fraction=float(np.mean(changed)) if changed else None,selected_windows=sorted(selected),classes=rows)
                records.append(record);print(case,policy,fraction,legacy,flush=True)
        dump_json(out/'cases.json',records)
        if windows:
            fields=sorted(set().union(*(w.keys() for w in windows)))
            with (out/'windows.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(windows)
    summary=[]
    for key in dict.fromkeys((r['policy'],r['budget']) for r in records):
        rs=[r for r in records if (r['policy'],r['budget'])==key]; summary.append(dict(policy=key[0],budget=key[1],legacy_dice=float(np.mean([r['legacy_dice'] for r in rs])),context_rate=float(np.mean([r['context_rate'] for r in rs])),cases=len(rs),large_forward_count=sum(r['large_forward_count'] for r in rs),replay_seconds=float(np.mean([r['replay_seconds'] for r in rs]))))
    dump_json(out/'summary.json',dict(args=vars(a),architecture=arch,local_shape=local,context_shape=context,weighting=weighting,results=summary,latency_note='Replay includes crop+forward+CPU blend, excludes scan; not deployable latency. Oracle is GT-based additive ROI gain upper bound only at matched single-candidate count.'))

if __name__=='__main__': main()
