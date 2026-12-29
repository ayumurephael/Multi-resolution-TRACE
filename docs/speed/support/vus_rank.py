"""Independent vectorized VUS cross-check on all files, including historical CPU scores."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import numpy as np
import pandas as pd
from check_vus import ranks


def volume(y, rank, period):
    # For descending thresholds, a point with rank r is predicted at the last r thresholds.
    def counts(rank, w=None):
        return np.bincount(rank, weights=w, minlength=251)[:0:-1].cumsum(dtype=float)
    npos = y.sum()
    length = len(y)
    widths = np.flatnonzero(np.diff(np.r_[0, y, 0]))
    starts = widths[::2]
    ends = widths[1::2] - 1
    n_pred = counts(rank)
    base = counts(rank[y > 0])
    # Only the immediate neighbors can extend into the gap between consecutive events.
    # For nonnegative weights capped at one, any farther extension is saturated whenever
    # both sides are covered. Use the exact per-event scatter for overlapping extensions.
    result = []
    for w in range(period+1):
        h = w//2
        new = np.r_[True, ends[:-1] + h < starts[1:]-h]
        ids = np.flatnonzero(new)
        lo = np.maximum(starts[ids] - h,0)
        hi = np.minimum(ends[np.r_[ids[1:],len(ends)]-1] + h + 1,length)
        # Presence is the maximum rank over each merged segment.
        boundaries = np.empty(2*len(lo),dtype=int)
        boundaries[::2], boundaries[1::2] = lo, hi
        if boundaries[-1] == length:
            boundaries = boundaries[:-1]
        exist = counts(np.maximum.reduceat(rank,boundaries)[::2]) / len(lo)
        if h:
            delta = np.arange(1,h+1)
            weight = np.sqrt(1.-delta/w)
            ext = np.zeros(length)
            for target in (starts[:,None]-delta,ends[:,None]+delta):
                valid=(target>=0)&(target<length)
                np.add.at(ext, target[valid], np.broadcast_to(weight,target.shape)[valid])
            f=(ext>0)&(y==0)
            padding=counts(rank[f],np.minimum(ext[f],1.))
        else:
            padding=0.
        tp=base+padding
        p=npos+padding/2
        tpr=exist*np.minimum(1.,tp/p)
        fpr=(n_pred-tp)/(length-p)
        recall=np.r_[0.,tpr,1.]
        roc=np.dot(np.diff(np.r_[0.,fpr,1.]),(recall[1:]+recall[:-1])*.5)
        pr=np.dot(np.diff(recall[:-1]),tp/n_pred)
        result.append((roc,pr))
    return np.mean(result,axis=0)


def calc(row):
    name=row['file']
    ref=refs[name]
    cpu=np.load(args.replay/(row['task']+row['csv_sha']+'.npy'),allow_pickle=False)
    v=np.load(args.save/Path(name).with_suffix('.npy'),allow_pickle=False)
    y=pd.read_csv(args.data/('TSB-AD-'+row['task'])/name,dtype=np.float32).dropna().to_numpy()[:,-1].astype(int)
    rc,rv=ranks(cpu),ranks(v)
    differences=np.abs(rc-rv)
    cr,cp=volume(y,rc,int(row['period']))
    nr,npr=volume(y,rv,int(row['period'])) if np.any(differences) else (cr,cp)
    orig=ref['metrics']
    return dict(file=name,task=row['task'],n=row['n'],n_changed_points=int(np.count_nonzero(differences)),
                n_changed_decisions=int(differences.sum()),score_sha=hashlib.sha256(v.tobytes()).hexdigest(),
                cpu_sha=hashlib.sha256(cpu.tobytes()).hexdigest(),cpu_pr=orig['VUS-PR'],cpu_roc=orig['VUS-ROC'],
                new_pr=float(npr),new_roc=float(nr),pr_delta=float(npr-cp),roc_delta=float(nr-cr),
                check_pr=float(cp-orig['VUS-PR']),check_roc=float(cr-orig['VUS-ROC']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--save',type=Path,required=True)
    p.add_argument('--metrics',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('manifest.json'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    refs={r['file']:r for r in json.loads(args.metrics.read_bytes())}
    rows=json.loads(args.manifest.read_bytes())
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('fork')) as pool,args.output.open('x') as out:
        for i,r in enumerate(pool.map(calc,sorted(rows,key=lambda t:-t['period']*t['n']))):
            print(json.dumps(r),file=out,flush=True)
            if max(abs(r[k]) for k in ('check_pr','check_roc'))>1e-10 or i%100==0:
                print(i,r['file'],r['check_pr'],r['check_roc'])
