"""Untimed audit of public ML frameworks for the opaque CPU-only submission.
Observe public scikit-learn calls without inspecting the proprietary executable.
"""
import argparse, collections, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from bench_classical import INPUTS, mw, hp

def check(benchmarks,n):
    _,prefix,name,digest=INPUTS['U']
    path=benchmarks/'TSB-AD-U'/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    x=np.ascontiguousarray(pd.read_csv(path).dropna().iloc[:n,:-1].to_numpy(dtype=np.float64))
    calls=collections.Counter()
    modules=[]
    def observe(frame,event,arg):
        if event!='call' or frame.f_code.co_name not in ('fit','fit_transform','fit_predict','partial_fit','predict','predict_proba','transform'):
            return
        pkg=frame.f_globals.get('__name__','')
        if pkg.startswith('sklearn.'):
            calls[pkg.split('.')[1]]+=1
    def hook(mod,inputs):
        modules.append(id(mod))
    handle=torch.nn.modules.module.register_module_forward_pre_hook(hook)
    try:
        sys.setprofile(observe)
        y=mw.run_VERITY_AD(x[:prefix],x,**hp.Optimal_Uni_algo_HP_dict['VERITY_AD'])
        assert len(y)==n and np.isfinite(y).all()
    finally:
        sys.setprofile(None)
        handle.remove()
    return dict(method='VERITY-AD',task='U',n=n,torch_modules=len(set(modules)),
                sklearn_nn_public_calls=calls['neural_network'],sklearn_calls_by_package=dict(calls))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--benchmarks',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    results=[check(args.benchmarks,n) for n in (2048,8192)]
    print(results)
    args.out.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
