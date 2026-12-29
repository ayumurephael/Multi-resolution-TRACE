"""Separate untimed audit of non-neural state lengths. Run in NumPy 1.26.4 environment."""
import argparse, random, json, traceback, importlib, warnings, hashlib
from pathlib import Path
import numpy as np
import torch, pandas as pd
from bench_classical import MAP, mw, hp, INPUTS

def shape(x):
    return list(map(int,x.shape))

def details(method, x):
    if method=="PCA":
        return dict(components=shape(x.components_))
    if method=="OCSVM":
        return dict(support_vectors=shape(x.detector_.support_vectors_))
    if method.endswith("IForest"):
        trees=x.detector_.estimators_
        return dict(trees=len(trees),nodes=sum(int(t.tree_.node_count) for t in trees))
    if method=="KMeansAD":
        return dict(centers=shape(x.model.cluster_centers_))
    if method=="HBOS":
        return dict(hist=shape(x.hist_),edges=shape(x.bin_edges_))
    if method=="LOF":
        return dict(fit_X=shape(x.detector_._fit_X))
    if method=="KNN":
        return dict(fit_X=shape(x.neigh_._fit_X))
    if method=="CBLOF":
        return dict(centers=shape(x.cluster_centers_))

def audit(benchmarks):
    torch.set_num_threads(1)
    warnings.simplefilter('ignore')
    for task,(c,prefix,name,digest) in INPUTS.items():
        file=benchmarks/('TSB-AD-'+task)/name
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
        values=pd.read_csv(file).dropna().iloc[:,:-1].to_numpy(dtype=np.float64)
        registry=hp.Optimal_Uni_algo_HP_dict if task=='U' else hp.Optimal_Multi_algo_HP_dict
        for n in (2048,8192):
            x=np.ascontiguousarray(values[:n])
            if c==1:
                yield dict(method="period",task=task,n=n,values=[int(mw.find_length_rank(x,rank=i)) for i in (1,2,3)])
            for method in ('PCA','OCSVM','IForest','Sub-IForest','KMeansAD','HBOS','LOF','KNN','CBLOF'):
                key=MAP[method]['UM'.index(task)]
                if key is None:continue
                k=key.removeprefix('Sub_').removesuffix('_U')
                cls=getattr(importlib.import_module("TSB_AD.models."+k),k)
                entry='fit_predict' if method=='KMeansAD' else 'fit'
                f=getattr(cls,entry)
                refs=[]
                def measure(self,*args,**kw):
                    y=f(self,*args,**kw)
                    refs.append(self)
                    return y
                setattr(cls,entry,measure)
                try:
                    np.random.seed(2024)
                    random.seed(2024)
                    torch.manual_seed(2024)
                    signal=x.copy()
                    args=(signal[:prefix],signal) if key in mw.Semisupervise_AD_Pool else (signal,)
                    y=getattr(mw,'run_'+key)(*args,**registry[key])
                    assert np.isfinite(y).all() and len(y)==len(x)
                    yield dict(method=method,task=task,n=n,**details(method,refs[-1]))
                except Exception:
                    print("FAILED",method,key,task,n, [list(v.__dict__) for v in refs])
                    traceback.print_exc()
                finally:
                    setattr(cls,entry,f)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('--benchmarks',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    states=list(audit(args.benchmarks))
    args.out.write_text(json.dumps(states,indent=2)+'\n',encoding='utf-8')
    print('DONE',len(states))
