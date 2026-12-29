"""Compare saved candidate predictions with the original PyTorch CUDA readout."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import io
import json
import time
import numpy as np
import pandas as pd
import torch
import old


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--u', type=Path, required=True)
    p.add_argument('--m', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=Path('manifest.json'))
    p.add_argument('--save', type=Path, required=True)
    p.add_argument('--progress', type=Path, required=True)
    p.add_argument('--priority', type=Path, help='Prioritize any changed official VUS values from check_vus.py')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--watch', type=Path, help='Stop after the current record when this file exists')
    args=p.parse_args()
    torch.set_num_threads(1)
    assert torch.cuda.mem_get_info()[0] > 16 * 2**30
    torch.cuda.set_per_process_memory_fraction(2500 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    print(torch.cuda.get_device_name(), torch.__version__, torch.cuda.mem_get_info())
    rows=json.loads(args.manifest.read_bytes())
    seen={}
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            v=json.loads(line)
            seen[v['file']]=v
    key=lambda r:(r['csv_sha'],r['native_sha'])
    cache={key(r):seen[r['file']] for r in rows if r['file'] in seen}
    todo={r['file']:r for r in rows if r['file'] not in seen}
    def load(row):
        task,name=row['task'],row['file']
        data=(args.data/('TSB-AD-'+task)/name).read_bytes()
        assert sha(data)==row['csv_sha'],name
        arr=pd.read_csv(io.BytesIO(data),dtype=np.float32).dropna().to_numpy()
        assert arr.shape==(row['n'],row['channels']+1)
        path=(args.u if task=='U' else args.m)/Path(name).with_suffix('.npz')
        with np.load(path,allow_pickle=False) as z:
            raw=tuple(z[('s' if task=='U' else 'z')+str(d)].astype('d') for d in old.RATES)
        assert sha(b''.join(x.tobytes() for x in raw))==row['native_sha'],name
        return arr[:,:-1],old.calibrate(raw)
    def read(path):
        if not path or not path.exists():return {}
        return {r['file']: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.endswith('}'))}
    with torch.inference_mode(), args.output.open('a') as log:
        while todo and not (args.watch and args.watch.exists()):
            ready=read(args.progress)
            priority=read(args.priority)
            items=[r for r in todo.values() if r['file'] in ready]
            if not items:
                time.sleep(2)
                continue
            def order(r):
                d=priority.get(r['file'],{})
                return (key(r) not in cache,not (d.get('pr_delta') or d.get('roc_delta')),r['task']=='M',r['n']*r['channels'])
            for row in sorted(items,key=order)[:5]:
                if args.watch and args.watch.exists():break
                name=row['file']
                if key(row) in cache:
                    prior=cache[key(row)]
                    assert prior['candidate']==ready[name]['sha256']
                    out=dict(prior,file=name,duplicate_of=prior['file'])
                else:
                    x,y=load(row)
                    v=np.load(args.save/Path(name).with_suffix('.npy'),allow_pickle=False)
                    assert sha(v.tobytes())==ready[name]['sha256']
                    start=time.monotonic()
                    ref=old.support_scores(x,y,device='cuda')
                    out=dict(file=name,task=row['task'],n=len(x),channels=x.shape[1],seconds=time.monotonic()-start,
                             abs_max=float(np.max(np.abs(v-ref))),mismatches=int(np.sum(v!=ref)),
                             candidate=sha(v.tobytes()),reference=sha(ref.tobytes()))
                    cache[key(row)]=out
                print(json.dumps(out),file=log,flush=True)
                del todo[name]
                if len(todo)%20==0 or out['mismatches']:print(len(todo),name,out['abs_max'],out['mismatches'])
if __name__=='__main__':
    main()
