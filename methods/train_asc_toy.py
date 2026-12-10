"""Online synthetic training + paired counterfactual held-out evaluation."""
from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from models.asc_unet import ASCUNet3D
from experiments.asc_unet.research_core import ResearchModel, crop_pair, collate, MaskedSegmentationLoss, dump_json
from experiments.asc_unet.online_toy import scene


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--architecture',choices=['local','large','asc','cross','cross_multi','preview'],default='cross');p.add_argument('--semantic_mode',choices=['identity','large_kernel','global_attention'],default='identity');p.add_argument('--out',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=2026);p.add_argument('--steps',type=int,default=1500);p.add_argument('--eval_cases',type=int,default=64);p.add_argument('--distance',type=int,default=4);p.add_argument('--radius',type=int,default=3);p.add_argument('--lr',type=float,default=.001);p.add_argument('--context_shape',type=int,nargs=3,default=[64,64,64]);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);local=(32,32,32);ctx=tuple(a.context_shape)
    if any((c-l)%32 for c,l in zip(ctx,local)):raise ValueError('Use phase-aligned symmetric context shapes (context-local divisible by 32)')
    base=ASCUNet3D(num_classes=3,feature_channels=(4,8,16,32,64),context_shapes=(ctx,),context_mode=a.semantic_mode,enable_context=a.architecture not in ('local','large'),enable_gain_predictor=False,dropout=0.)
    m=ResearchModel(base,a.architecture,heads=4).to(a.device);crit=MaskedSegmentationLoss(3);opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    def make(s,cf=False):
        return collate([crop_pair(torch.from_numpy(s['counterfactual' if cf else 'image'])[None],torch.from_numpy(s['counterfactual_label' if cf else 'label']),s['origin'],local,ctx,(1,1,1),'toy')],a.device)
    def run(b):
        if a.architecture=='local': z=m.local(b); return z,z
        if a.architecture=='large': return m.local(b),m.large(b)[1]
        l,c,_=m.pair(b);return l,c
    m.train()
    for i in range(a.steps):
        s=scene(rng,'ambiguous' if i%2==0 else 'clear',a.distance,a.radius,local,ctx);b=make(s);opt.zero_grad();l,c=run(b)
        loss=crit(c,b['target'],b['local_mask']) if a.architecture=='large' else .5*(crit(l,b['target'],b['local_mask'])+crit(c,b['target'],b['local_mask']))
        loss.backward();opt.step()
        if (i+1)%100==0: print(i+1,float(loss.detach()),flush=True)
    m.eval();rows=[];test=np.random.default_rng(a.seed+100000)
    with torch.inference_mode():
        for i in range(a.eval_cases):
            s=scene(test,'ambiguous' if i%2==0 else 'clear',a.distance,a.radius,local,ctx)
            b=make(s);b2=make(s,True);l,c=run(b);l2,c2=run(b2);mask=b['target']>0
            def acc(z,t):return float((z.argmax(1)[mask]==t[mask]).float().mean())
            rows.append(dict(kind=s['kind'],local_acc=acc(l,b['target']),context_acc=acc(c,b['target']),cf_context_acc=acc(c2,b2['target']),local_cf_max_diff=float((l-l2).abs().max()),context_flip=float((c.argmax(1)[mask]!=c2.argmax(1)[mask]).float().mean())))
    summary={k:{metric:float(np.mean([r[metric] for r in rows if r['kind']==k])) for metric in rows[0] if metric!='kind'} for k in ('ambiguous','clear') if any(r['kind']==k for r in rows)}
    dump_json(out/'report.json',dict(args=vars(a),summary=summary,cases=rows));torch.save(m.state_dict(),out/'model.pth');print(summary)
if __name__=='__main__':main()
