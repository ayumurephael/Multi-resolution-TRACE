"""Recompute only the support readout using SHA-verified frozen six-rate logit archives."""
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
import final
import old


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Directory containing TSB-AD-U and TSB-AD-M')
    parser.add_argument('--u', type=Path, required=True, help='U six-rate NPZ files')
    parser.add_argument('--m', type=Path, required=True, help='M six-rate NPZ files')
    parser.add_argument('--manifest', type=Path, default=Path('manifest.json'))
    parser.add_argument('--replay', type=Path, help='Optional saved CPU reference .npy directory')
    parser.add_argument('--cuda-ref', action='store_true', help='Run previous PyTorch CUDA readout as well')
    parser.add_argument('--output', type=Path, required=True, help='Resumable JSON lines')
    parser.add_argument('--save', type=Path, help='Optional output directory for metric recomputation')
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert torch.cuda.mem_get_info()[0] > 16 * 2**30
    torch.cuda.set_per_process_memory_fraction(5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    print(torch.cuda.get_device_name(), torch.__version__, torch.cuda.mem_get_info())
    records = json.loads(args.manifest.read_text(encoding='utf8'))
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    seen = {}
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            seen[row['file']] = row
    def load(row):
        task, name = row['task'], row['file']
        data = (args.data / ('TSB-AD-' + task) / name).read_bytes()
        assert sha(data) == row['csv_sha'], name
        arr = pd.read_csv(io.BytesIO(data), dtype=np.float32).dropna().to_numpy()
        assert arr.shape == (row['n'], row['channels'] + 1)
        path = (args.u if task == 'U' else args.m) / Path(name).with_suffix('.npz')
        with np.load(path, allow_pickle=False) as z:
            raw = tuple(z[('s' if task == 'U' else 'z') + str(d)].astype('d') for d in final.RATES)
        assert sha(b''.join(x.tobytes() for x in raw)) == row['native_sha'], name
        return arr[:, :-1], final.calibrate(raw)
    todo = [r for r in records if r['file'] not in seen]
    pending = {}
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as pool, args.output.open('a') as log:
        for k, row in enumerate(todo):
            for j in range(k, min(k+3, len(todo))):
                if j not in pending:
                    pending[j] = pool.submit(load, todo[j])
            x, native = pending.pop(k).result()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            v = final.support_scores(x, native, device='cuda')
            assert v.shape == (len(x),) and np.isfinite(v).all()
            out = dict(file=row['file'],task=row['task'],n=len(x),channels=x.shape[1],sha256=sha(v.tobytes()),
                       seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            def check(label, ref):
                assert ref.shape == v.shape and np.isfinite(ref).all()
                out[label] = dict(sha256=sha(ref.tobytes()), max_abs=float(np.max(np.abs(v-ref))),
                                  mean_abs=float(np.mean(np.abs(v-ref))), mismatches=int(np.sum(v != ref)))
            if args.replay:
                check('cpu', np.load(args.replay / (row['task']+row['csv_sha']+'.npy'),allow_pickle=False))
            if args.cuda_ref:
                check('cuda',old.support_scores(x,native,device='cuda'))
            if args.save:
                np.save(args.save / Path(row['file']).with_suffix('.npy'), v)
            print(json.dumps(out), file=log, flush=True)
            if k % 10 == 0 or k+1 == len(todo):
                print(k+1, len(todo), row['file'], out.get('cpu',{}).get('max_abs'), out.get('cuda',{}).get('max_abs'))


if __name__ == '__main__':
    main()
