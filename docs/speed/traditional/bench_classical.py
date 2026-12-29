"""TSB-AD leaderboard timing on two development arrays, without using labels.

Use the PR #108 checkout from commit 5ede87ac45a10b3154580a6158f57c2c0774aa3d.
Set OMP_NUM_THREADS, NUMEXPR_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS
and NUMBA_NUM_THREADS to 1. Run each group in an independent process.
"""
import argparse, functools, hashlib, importlib, json, os, random, time, traceback, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from TSB_AD import HP_list as hp, model_wrapper as mw

INPUTS = {
    "U": (1, 1362, "003_NAB_id_3_WebService_tr_1362_1st_1462.csv",
          "39746eb9f69b47e974f10009ddc12ec9e709a02f73064bf102b381b416159d9c"),
    "M": (19, 2048, "040_GHL_id_9_Sensor_tr_50000_1st_92001.csv",
          "c2a0f29c6af262fb16251d4663d5e56ef3dc8085f8a278ca2965e37901230699"),
}
# Map leaderboard names to the split-specific keys in the official HP registry.
MAP = {
    "PCA": ("Sub_PCA","PCA"), "KShapeAD":("KShapeAD",None),
    "POLY":("POLY",None), "Series2Graph":("Series2Graph",None),
    "KMeansAD":("KMeansAD_U","KMeansAD"), "MatrixProfile":("MatrixProfile",None),
    "SAND":("SAND",None), "SR":("SR",None),
    "IForest":("IForest","IForest"), "RobustPCA":(None,"RobustPCA"),
    "Sub-IForest":("Sub_IForest",None), "CBLOF":(None,"CBLOF"),
    "MCD":("Sub_MCD","MCD"), "OCSVM":("Sub_OCSVM","OCSVM"),
    "EIF":(None,"EIF"), "COPOD":(None,"COPOD"), "HBOS":("Sub_HBOS","HBOS"),
    "LOF":("Sub_LOF","LOF"), "KNN":("Sub_KNN","KNN"),
    "KNN-MeanRef":("KNN_MeanRef",None), "GravBits":(None,"GravBits"),
    "DualRefKNN":("DualRefKNN","DualRefKNN"), "DR-kNN":("DRkNN","DRkNN"),
    "NeuroPrism":("NeuroPrism","NeuroPrism"), "PrismAD":("PrismAD","PrismAD"),
    "MMPAD":("MMPAD","MMPAD"),"MSGeomAD":("MSGeomAD",None),
    "TopoVoid-0.2B-Acoustic":("TopoVoid_02B_Acoustic","TopoVoid_02B_Acoustic"),
    "VERITY-AD":("VERITY_AD",None)
}
GROUPS = {
  "classic": "PCA POLY KMeansAD SR IForest Sub-IForest HBOS COPOD LOF KNN",
  "fitted": "MCD OCSVM RobustPCA CBLOF KNN-MeanRef",
  "grav": "GravBits", "eif":"EIF", "geom":"MSGeomAD",
  "dists": "MMPAD DR-kNN DualRefKNN PrismAD NeuroPrism",
  "stumpy": "MatrixProfile KShapeAD SAND", "series":"Series2Graph",
  "verity":"VERITY-AD", "topo":"TopoVoid-0.2B-Acoustic"
}
def sync():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()

def run_once(method, key, level, data, prefix, repeats, out):
    param = (hp.Optimal_Uni_algo_HP_dict if level=="U" else hp.Optimal_Multi_algo_HP_dict)[key]
    semi=key in mw.Semisupervise_AD_Pool
    assert semi or key in mw.Unsupervise_AD_Pool
    run=getattr(mw, "run_"+key)
    sections={}
    stack=[]
    local_cls = key.removeprefix("Sub_")
    if local_cls in {"MCD","OCSVM","PrismAD","NeuroPrism","DualRefKNN","GravBits"}:
        cls=getattr(importlib.import_module("TSB_AD.models."+local_cls),local_cls)
        for attr in ("fit","decision_function"):
            fun=getattr(cls,attr)
            def timed(*args, _fun=fun, _attr=attr, **kw):
                sync()
                t=time.perf_counter()
                val=_fun(*args,**kw)
                sync()
                sections[_attr]=sections.get(_attr,0.)+time.perf_counter()-t
                return val
            stack.append((cls,attr,fun))
            setattr(cls,attr,timed)
    counts=[]
    def on_start(mod,args):
        if mod.__class__.__name__=="ChannelMAEV2":
            counts.append(sum(x.numel() for x in mod.parameters()))
    try:
        for rep in range(1+repeats):
            sections.clear()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            handle=torch.nn.modules.module.register_module_forward_pre_hook(on_start) if method=="NeuroPrism" and rep==0 else None
            np.random.seed(2024)
            random.seed(2024)
            torch.manual_seed(2024)
            signal=data.copy()
            call=(signal[:prefix],signal) if semi else (signal,)
            sync()
            tic=time.perf_counter()
            result=run(*call,**param)
            sync()
            wall=time.perf_counter()-tic
            if handle:
                handle.remove()
            y=np.asarray(result).ravel()
            if len(y)!=len(data) or not np.isfinite(y).all():
                raise ValueError(f"Invalid output: length={len(y)}, expected={len(data)}, nonfinite={np.sum(~np.isfinite(y))}")
            assert len(set(counts))<=1
            row=dict(task=level,source=INPUTS[level][2],n=len(data),c=data.shape[1],method=method,key=key,rep=rep,seconds=wall,
                     sections=sections,parameters=max(counts,default=0) if method not in {"VERITY-AD","TopoVoid-0.2B-Acoustic"} else "undisclosed",
                     hardware=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Xeon Platinum 8558",
                     torch=str(torch.__version__),np_version=np.__version__,tsb_tr=prefix if semi else 0,
                     hps=param,peak_mib=(torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else 0),
                     sha=hashlib.sha256(y.tobytes()).hexdigest())
            with out.open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
            print(method,key,level,len(data),rep,round(wall,4), row['parameters'],row['peak_mib'],flush=True)
    finally:
        for cls,attr,fun in stack:setattr(cls,attr,fun)

def main(args):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(5*(1<<30)/torch.cuda.get_device_properties(0).total_memory)
    inputs={}
    for t,(c,prefix,name,digest) in INPUTS.items():
        file=args.benchmarks/("TSB-AD-"+t)/name
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
        inputs[t]=pd.read_csv(file).dropna().iloc[:,:-1].to_numpy(dtype=np.float64)
        assert inputs[t].shape[1]==c and len(inputs[t])>=8192
    for m in (args.methods or GROUPS[args.group].split()):
        for level,func in zip("UM",MAP[m]):
            if not func:continue
            for length in [2048,8192]:
                try:
                    run_once(m,func,level,np.ascontiguousarray(inputs[level][:length]),INPUTS[level][1],3,args.out)
                except Exception:
                    print(f"FAILED {m} {level} {length}",flush=True)
                    traceback.print_exc()
    print("DONE",args.group)
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--benchmarks",type=Path,required=True)
    cli.add_argument("--group",choices=GROUPS,required=True)
    cli.add_argument("--methods",nargs="+")
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args())
