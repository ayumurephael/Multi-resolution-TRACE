"""Official external HYDRA package, TheDatumOrg/HYDRA 5f76abee37833eed0365c2da69f1afc2d22ef0ab."""
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from HYDRA import HYDRA_loader as loader
from HYDRA.models.HNSW_index import ANNIndex
from bench_classical import INPUTS

def main(args):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available(), "Run on CPU with CUDA_VISIBLE_DEVICES empty"
    backend=ANNIndex().backend
    if args.mode=='approx':assert backend=='hnsw'
    key="HYDRA_"+args.mode
    for task,(c,prefix,name,digest) in INPUTS.items():
        path=args.benchmarks/("TSB-AD-"+task)/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        data=pd.read_csv(path).dropna().iloc[:,:-1].to_numpy(dtype=np.float64)
        for n in [2048,8192]:
            for rep in range(4):
                np.random.seed(2024)
                random.seed(2024)
                torch.manual_seed(2024)
                x=np.ascontiguousarray(data[:n]).copy()
                assert x.shape==(n,c)
                def run():
                    detector=loader.HYDRA(64,mode=args.mode)
                    detector.compress_and_score_multi(x)
                    scores,_=detector.ensemble_maxpool_windows()
                    return scores.ravel()
                tic=time.perf_counter()
                y=run()
                wall=time.perf_counter()-tic
                assert y.shape==(n,) and np.isfinite(y).all()
                row=dict(task=task,source=name,n=n,c=c,method="HYDRA" if args.mode=='approx' else 'HYDRA (Exact)',
                    key=key,rep=rep,seconds=wall,sections={},parameters=0,hardware="Xeon Platinum 8558",
                    torch=str(torch.__version__),np_version=np.__version__,tsb_tr=0,
                    hps=dict(win_size=64,mode=args.mode,backend=backend if args.mode=='approx' else 'sklearn',K=2,stride=1,random_state=42),
                    peak_mib=0,sha=hashlib.sha256(y.tobytes()).hexdigest())
                with args.out.open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
                print(key,task,n,rep,wall,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--benchmarks',type=Path,required=True)
    cli.add_argument('--mode',choices=['exact','approx'],required=True)
    cli.add_argument('--out',type=Path,required=True)
    main(cli.parse_args())
