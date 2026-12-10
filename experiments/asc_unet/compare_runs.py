"""Patient-paired comparison of evaluation outputs; one seed at a time."""
from pathlib import Path
import argparse,json
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--a',required=True);p.add_argument('--b',required=True);p.add_argument('--policy_a',default='local');p.add_argument('--policy_b',default='fixed');p.add_argument('--budget_a',type=float);p.add_argument('--budget_b',type=float);p.add_argument('--bootstrap',type=int,default=10000);p.add_argument('--seed',type=int,default=2026);p.add_argument('--out',required=True);args=p.parse_args()
    def load(path,policy,budget):
        rows=json.loads(Path(path).read_text());rs=[r for r in rows if r['policy']==policy and r['budget']==budget];m={r['case_id']:r for r in rs}
        if not rs or len(m)!=len(rs): raise ValueError('No rows or duplicate cases for specified policy/budget')
        return m
    a,b=load(args.a,args.policy_a,args.budget_a),load(args.b,args.policy_b,args.budget_b)
    if set(a)!=set(b): raise ValueError('Case sets differ; refusing unmatched comparisons')
    ids=sorted(a);d=np.array([b[k]['legacy_dice']-a[k]['legacy_dice'] for k in ids]);rng=np.random.default_rng(args.seed)
    if args.bootstrap<=0:raise ValueError('bootstrap must be positive')
    boot=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(args.bootstrap)])
    result=dict(cases=len(d),mean_a=float(np.mean([a[k]['legacy_dice'] for k in ids])),mean_b=float(np.mean([b[k]['legacy_dice'] for k in ids])),mean_delta=float(d.mean()),delta_ci95=np.quantile(boot,[.025,.975]).tolist(),positive_cases=int((d>0).sum()),negative_cases=int((d<0).sum()),patient_deltas=dict(zip(ids,d.tolist())),note='Patient bootstrap conditional on the fitted checkpoints; not a multi-seed confidence interval.')
    Path(args.out).write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
if __name__=='__main__': main()
