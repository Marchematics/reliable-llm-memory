"""Calibrate capped attention allocation on LongBench score and feature rows."""
import argparse
import json
from pathlib import Path
import numpy as np

TASKS=('hotpotqa','2wikimqa','qasper','passage_retrieval_en')


def calibrate(jobs, features, prefix, target=.95):
    cal, test=[], []
    for task in TASKS:
        rows=[json.loads(l) for l in (jobs/f'{prefix}_lb_{task}'/'rows.jsonl').read_text().splitlines() if l.strip()]
        feats={f['idx']:f for f in (json.loads(l) for l in (features/f'{task}_features.jsonl').read_text().splitlines() if l.strip())}
        joined=[{**r,'feat':feats[r['idx']]} for r in rows if r['idx'] in feats]
        if len(joined)<2:
            raise ValueError(f'Insufficient joined examples for {task}')
        mid=len(joined)//2
        cal.extend(joined[:mid]);test.extend(joined[mid:])
    budgets=sorted({a['slots'] for r in cal for a in r['arms'] if a['slots'] is not None})
    def full(r):
        return next(a for a in r['arms'] if a['selector']=='full')
    def pick(r,tau,cap):
        need=min(cap,r['feat']['M_tau'][tau])
        return next((b for b in budgets if b>=need),None)
    def arm(r,b):
        return next((a for a in r['arms'] if a['selector']=='qcc' and a['slots']==b),full(r)) if b is not None and b<r['length'] else full(r)
    full_cal=sum(full(r)['score'] for r in cal)
    if full_cal<=0:
        raise ValueError('Full calibration score must be positive')
    best=None
    for tau in ('0.3','0.2','0.1'):
        for cap in (1024,2048,4096):
            arms=[arm(r,pick(r,tau,cap)) for r in cal]
            retention=sum(a['score'] for a in arms)/full_cal
            mean_bytes=float(np.mean([a['peak_bytes'] for a in arms]))
            if retention>=target and (best is None or mean_bytes<best[0]):
                best=(mean_bytes,tau,cap)
    if best is None:
        raise ValueError('No candidate reaches the calibration target')
    _,tau,cap=best
    chosen=[arm(r,pick(r,tau,cap)) for r in test]
    full_test=sum(full(r)['score'] for r in test)
    mean_bytes=float(np.mean([a['peak_bytes'] for a in chosen]))
    return dict(tau=tau,cap_max=cap,n_cal=len(cal),n_test=len(test),
                test_retention=sum(a['score'] for a in chosen)/full_test,
                mean_mb=mean_bytes/2**20,
                savings_vs_full=1-mean_bytes/np.mean([full(r)['peak_bytes'] for r in test]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=calibrate(args.jobs,args.features,args.prefix)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
