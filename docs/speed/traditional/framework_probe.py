"""Untimed PyTorch parameter counts as observed through the public module API.
Zero observable parameters in this probe do not rule out other backends.
Do not use for elapsed times: hooks interfere with optimizations.
"""
import argparse, collections, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from bench_classical import MAP, INPUTS, mw, hp

def probe(method,task,benchmarks):
    c,prefix,name,digest=INPUTS[task]
    path=benchmarks/("TSB-AD-"+task)/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    x=np.ascontiguousarray(pd.read_csv(path).dropna().iloc[:2048,:-1].to_numpy(dtype=np.float64))
    assert x.shape==(2048,c)
    key=MAP[method]['UM'.index(task)]
    registry=hp.Optimal_Uni_algo_HP_dict if task=='U' else hp.Optimal_Multi_algo_HP_dict
    sizes=collections.Counter()
    seen={}
    def hook(module,inputs):
        if id(module) in seen:return
        seen[id(module)]=module
        sizes[sum(p.numel() for p in module.parameters())]+=1
    h=torch.nn.modules.module.register_module_forward_pre_hook(hook)
    try:
        y=getattr(mw,'run_'+key)(x[:prefix],x,**registry[key])
        assert len(y)==len(x) and np.isfinite(y).all()
        parameters={id(p):p.numel() for mod in seen.values() for p in mod.parameters()}
        return dict(method=method,task=task,n=len(x),nn_modules=len(seen),parameters=sum(parameters.values()),
                    max_recursive_count=max(sizes,default=0),distinct_parameter_tensors=len(parameters))
    finally:
        h.remove()

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--benchmarks',type=Path,required=True)
    cli.add_argument('--group',choices=['topo','verity'],required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction((1<<30)/torch.cuda.get_device_properties(0).total_memory)
    m="VERITY-AD" if args.group=="verity" else "TopoVoid-0.2B-Acoustic"
    with args.out.open("w",encoding='utf8') as output:
        for task in ('U','M') if args.group=='topo' else ('U',):
            record=probe(m,task,args.benchmarks)
            print(json.dumps(record),flush=True)
            output.write(json.dumps(record)+'\n')
            output.flush()
