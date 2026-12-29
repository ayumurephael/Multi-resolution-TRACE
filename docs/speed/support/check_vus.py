"""Check VUS equality by exact threshold decisions, recomputing changed cases with the official scorer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import io
import time
import numpy as np
import pandas as pd
from TSB_AD.evaluation.basic_metrics import generate_curve


def ranks(v):
    cuts = -np.sort(-v)[np.linspace(0, len(v)-1, 250).astype(int)]
    # Each point's decisions form a suffix in descending threshold order, even at ties.
    return np.searchsorted(cuts[::-1], v, side='right')


def compare(row):
    name = row['file']
    ref = refs[name]
    cpu = np.load(args.replay / (row['task']+row['csv_sha']+'.npy'), allow_pickle=False)
    v = np.load(args.save / Path(name).with_suffix('.npy'), allow_pickle=False)
    assert cpu.shape == v.shape == (row['n'],)
    assert ref['period'] == row['period'] and ref['h'] == row['csv_sha']
    differences = np.abs(ranks(v)-ranks(cpu))
    pr, roc = ref['metrics']['VUS-PR'], ref['metrics']['VUS-ROC']
    original_pr, original_roc = pr, roc
    if np.any(differences):
        raw = (args.data / ('TSB-AD-' + row['task']) / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['csv_sha']
        y = pd.read_csv(io.BytesIO(raw), dtype=np.float32).dropna().to_numpy()[:, -1].astype(int)
        *_, roc, pr = generate_curve(y, v, int(row['period']), 'opt', 250)
    return dict(file=name, task=row['task'], n=row['n'], n_changed_points=int(np.count_nonzero(differences)),
                n_changed_decisions=int(differences.sum()), score_sha=hashlib.sha256(v.tobytes()).hexdigest(),
                cpu_sha=hashlib.sha256(cpu.tobytes()).hexdigest(), cpu_pr=original_pr, cpu_roc=original_roc,
                new_pr=float(pr),new_roc=float(roc),pr_delta=float(pr-original_pr),roc_delta=float(roc-original_roc))


if __name__ == '__main__':
    import multiprocessing as mp
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('manifest.json'))
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--metrics', type=Path, required=True, help='Original CPU replay metrics JSON')
    parser.add_argument('--save', type=Path, required=True, help='Directory containing candidate .npy files')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--progress', type=Path, help='Optionally wait for verify.py JSONL entries')
    args = parser.parse_args()
    refs = {r['file']:r for r in json.loads(args.metrics.read_bytes())}
    rows = json.loads(args.manifest.read_bytes())
    todo = {r['file']:r for r in rows}
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            todo.pop(json.loads(line)['file'])
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool, args.output.open('a') as out:
        pending = {}
        start = time.monotonic()
        while todo or pending:
            ready = set(todo) if args.progress is None else {json.loads(line)['file'] for line in args.progress.read_text().splitlines() if line.endswith('}')}
            for f in list(todo):
                if f in ready:
                    pending[pool.submit(compare, todo.pop(f))] = f
            for job in list(pending):
                if job.done():
                    result = job.result()
                    print(json.dumps(result),file=out,flush=True)
                    del pending[job]
                    if result['n_changed_points'] or (len(todo)+len(pending))%50 == 0:
                        print(len(todo)+len(pending), result['file'], result['n_changed_points'], result['pr_delta'])
            if time.monotonic()-start > 1800:
                raise TimeoutError('Pending files: '+str(len(todo)))
            time.sleep(1)
