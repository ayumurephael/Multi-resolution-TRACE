"""Separate check of the only row with differing prediction digests."""
import argparse, hashlib, json, random
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from bench_classical import hp,mw,INPUTS

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--benchmarks',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction((1<<30)/torch.cuda.get_device_properties(0).total_memory)
    c,prefix,name,digest=INPUTS['M']
    path=args.benchmarks/'TSB-AD-M'/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    values=np.ascontiguousarray(pd.read_csv(path).dropna().iloc[:8192,:-1].to_numpy(dtype=np.float64))
    assert values.shape==(8192,c)
    outputs={}
    for i in range(12):
        np.random.seed(2024)
        random.seed(2024)
        torch.manual_seed(2024)
        x=values.copy()
        y=np.asarray(mw.run_DualRefKNN(x[:prefix],x,**hp.Optimal_Multi_algo_HP_dict['DualRefKNN'])).ravel()
        assert len(y)==len(x) and np.isfinite(y).all()
        outputs[hashlib.sha256(y.tobytes()).hexdigest()]=y.copy()
    obj=dict(method='DualRefKNN',task='M',n=len(values),repeats=12,unique=list(outputs),
             max_abs=max((float(np.max(np.abs(a-b))) for a,b in combinations(outputs.values(),2)),default=0.),
             max_amplitude=max(float(np.max(np.abs(a))) for a in outputs.values()))
    print(obj)
    args.out.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
