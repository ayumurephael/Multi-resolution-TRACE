"""A.5 model selection. Exact macro window RCA AP and micro parent point AP.

Run on each rank, passing the unwrapped model and the *validation* JointData
object. The work directory is private to this step and shared across ranks.
No distributed sampler padding. No per-rank or per-file AP averaging for TSAD.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from .data import atomic_json
from .evaluation.occupancy import _plan, validation_parent
from .joint_data.storage import atomic
from .raw_views import RATES, WINDOW, check
from .validation import average_precision


def _limits(budget):
    """Peak grid cells and physical cells per call; None keeps original wide batching."""
    if budget >= 6:
        return None
    grid = 32768 if budget <= 1 else 131072
    return grid, grid * max(RATES)


def _root_batch(t, n, budget):
    cap = _limits(budget)
    upper = (t+63)//64*64
    return max(1,min(32,(131072 if cap is None else cap[0])//(n*upper)))


def _parent_batch(t, n, budget):
    cap = _limits(budget)
    return max(1,min(8,(8388608 if cap is None else cap[1])//(t*n)))


def _batch_cost(stage, t, n, budget, remaining):
    """Count launches and data for one same-shape validation batch.

    One call is charged one full native grid (WINDOW by 128) for fixed overhead.
    This is a scheduling prior, independent of predictions or validation labels.
    """
    launch = WINDOW*128
    if stage == "root":
        k = min(remaining, _root_batch(t,n,budget))
        return k, launch + k*t*n
    k = min(remaining, _parent_batch(t,n,budget))
    fixed = _parent_window_batch(t,n,budget)
    calls, cells = 0, k*t*n
    for d in RATES:
        # Mirror detect_batch.read and _read: each same-length window group
        # flattens distinct physical slices across the current k records.
        grid = min(WINDOW,(t+d-1)//d)
        size = fixed or max(1,min(32,131072//(grid*n),4194304//(grid*n*d)))
        for group in _plan(t,d)[0]:
            jobs = len(group)*k
            calls += (jobs+size-1)//size
            _,left,right = group[0]
            cells += jobs*n*((right-left+d-1)//d)
    return k, launch*calls + cells


def _part(order, width, length, rank, world, budgets=None, *, stage="root"):
    """Schedule the largest restricted jobs first, independent of labels and rank timing."""
    ordered = order[np.lexsort((length[order],width[order]))]
    if budgets is None:
        return ordered[rank::world]
    if (world != 6 or len(budgets) != world or
            any(isinstance(b, (bool, np.bool_)) or not isinstance(b, (int, np.integer))
                or b < 0 for b in budgets)):
        raise ValueError("Expected six nonnegative integer validation budgets")
    limits = [_limits(b) for b in budgets]
    if not any(limits):
        return ordered[rank::world]
    t = np.asarray(length[ordered], dtype=np.int64)
    n = np.asarray(width[ordered], dtype=np.int64)
    # Constrained shapes go first. Assign whole same-shape batches so that a
    # narrow rank's smaller packing capacity counts toward its projected load.
    edges = np.flatnonzero((t[1:] != t[:-1]) | (n[1:] != n[:-1]))+1
    groups = []
    for start,end in zip([0,*edges],[*edges,len(ordered)]):
        if start == end:
            continue
        T,N = int(t[start]),int(n[start])
        grid = (T if stage == "root" else min(T,WINDOW))*N
        ranks = [r for r,cap in enumerate(limits)
                 if cap is None or (grid <= cap[0] and T*N <= cap[1])]
        if not ranks:
            raise ValueError(f"No rank can fit one or more {stage} validation records")
        groups.append((len(ranks),-T*N,int(start),int(end),ranks))
    load = [0] * world
    owner = np.empty(len(ordered),dtype=np.int8)
    for _,_,i,end,ranks in sorted(groups):
        T,N = int(t[i]),int(n[i])
        if stage == "root" and N == 1:
            # These rows are counted for coverage but never run through the model.
            owner[i:end] = np.resize(ranks,end-i)
            continue
        costs = {r:_batch_cost(stage,T,N,budgets[r],end-i) for r in ranks}
        while i < end:
            for r in ranks:
                if costs[r][0] > end-i:
                    costs[r] = _batch_cost(stage,T,N,budgets[r],end-i)
            r = min(ranks,key=lambda j:load[j]+costs[j][1])
            count,work = costs[r]
            owner[i:i+count] = r
            load[r] += work
            i += count
    return ordered[owner == rank]


class _Progress:
    """Per-rank liveness, without introducing a collective on the hot path."""
    def __init__(self,path,total):
        self.path = path.with_suffix(".progress.json")
        self.start = self.last = time.perf_counter()
        self.total, self.done = int(total), 0
        self.add(0,force=True)

    def add(self,n,*,force=False):
        self.done += int(n)
        now = time.perf_counter()
        if force or now-self.last >= 60:
            atomic_json(self.path,dict(completed=self.done,total=self.total,
                                       elapsed_seconds=now-self.start,unix=time.time()))
            self.last = now


def _root_inputs(ds, ids, skipped, budget=6):
    """Do not run the model for sets whose AP is undefined. Labels never reach forward."""
    pending = defaultdict(list)
    cap = _limits(budget)
    batch_cells = 131072 if cap is None else cap[0]
    for idx in ids:
        row = ds.table[idx]
        n = int(row["n"])
        if row["mode"] == 0 or n == 1:
            skipped[0] += 1
            continue
        sample = ds[int(idx)]
        known = sample["channel_valid"] & sample["E"] & sample["R_known"]
        y = sample["R"] & known
        if not (y.any() and (known & ~y).any()):
            skipped[0] += 1
            continue
        t = len(sample["values"])
        if cap is not None and t*n > batch_cells:
            raise ValueError("Root validation record exceeds rank budget")
        # Limit padding to one small bin and never mix widths. Pad rows,
        # timestamps and observations explicitly; raw storage stays fp64.
        upper = (t+63)//64*64
        key = n, upper
        pending[key].append((int(idx),sample,known,y))
        if len(pending[key]) >= _root_batch(t,n,budget):
            yield _pack(pending.pop(key))
    for batch in pending.values():
        yield _pack(batch)


def _pack(batch):
    indices, samples, known, y = zip(*batch)
    lengths = torch.tensor([len(s["values"]) for s in samples])
    T = int(lengths.max())
    if any(s["values"].dtype != torch.float64 for s in samples):
        raise ValueError("Expected replayed fp64 validation inputs")

    def combine(k):
        parts = []
        for s in samples:
            v = s[k]
            if k != "channel_valid" and len(v) < T:
                v = F.pad(v,(0,0,0,T-len(v)) if v.ndim == 2 else (0,T-len(v)))
            parts.append(v)
        return torch.stack(parts)
    row_valid = torch.arange(T)[None,:] < lengths[:,None]
    args = [combine(k) for k in ("values","observed","time","channel_valid")]
    return tuple(indices), (*args, row_valid, torch.stack(known), torch.stack(y))


def _macro_ap(scores, known, y):
    """Tie-end precision at every positive, averaged over positives per row."""
    y = y & known
    above = (scores[:,None,:] >= scores[:,:,None]) & known[:,None,:]
    tp = (above & y[:,None,:]).sum(-1)
    precision = tp.double()/above.sum(-1).clamp_min(1)
    return (precision*y).sum(-1)/y.sum(-1)


def _prefetch(iterator):
    """Single producer. No simultaneous access to the same dataset handles."""
    it = iter(iterator)
    with ThreadPoolExecutor(max_workers=1) as executor:
        job = executor.submit(next,it,None)
        while (batch := job.result()) is not None:
            job = executor.submit(next,it,None)
            yield batch


def _parent_inputs(ds, ids, budget=6):
    pending = defaultdict(list)
    cap = _limits(budget)
    for idx in ids:
        t, n = int(ds.parents["T"][idx]), int(ds.parents["N"][idx])
        if cap is not None and (t*n > cap[1] or min(t,WINDOW)*n > cap[0]):
            raise ValueError("Parent validation record exceeds rank budget")
        record = ds.parent(int(idx))
        x, y, known = (record[k] for k in ("values","Y","Y_known"))
        if (x.shape != (t,n) or x.dtype != torch.float64 or
                y.shape != (t,) or known.shape != (t,) or
                not record["observed"].all() or not record["channel_valid"].all()):
            raise ValueError(f"Invalid complete validation parent {idx}")
        clock = record["time"].double()
        if clock.shape != (t,) or not torch.equal(clock-clock[0], torch.arange(t,dtype=torch.double)):
            raise ValueError(f"Non-native parent clock {idx}")
        key = t,n
        pending[key].append((x,y,known))
        if len(pending[key]) >= _parent_batch(t,n,budget):
            yield pending.pop(key)
    yield from pending.values()


def _parent_window_batch(t, n, budget):
    # detect_batch flattens distinct windows across parents. Capping only the
    # outer parent batch would not limit the model calls on a single long record.
    cap = _limits(budget)
    if cap is None:
        return None
    return min(32, cap[0]//(min(t,WINDOW)*n), cap[1]//(min(t,WINDOW*max(RATES))*n))


def _write(path, **fields):
    with atomic(path) as f:
        np.savez(f, **fields)


@torch.inference_mode()
def _root_part(net,ds,ids,device,path,budget=6):
    indices, aps = [], []
    skipped = [0]
    progress = _Progress(path,len(ids))
    unseen = torch.zeros((),dtype=torch.long,device=device)
    bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=bf16):
        for labels,cpu in _prefetch(_root_inputs(ds,ids,skipped,budget)):
            x,obs,clock,ch,rows,known,y = (v.to(device,non_blocking=True) for v in cpu)
            out = net(x,obs,clock,ch,rows,tasks="rca")
            # Historical protocol keeps known no-evidence coordinates with zero score.
            present = out["root_valid"]
            score = out["root_prob"].masked_fill(~present,0.)
            check((score.isfinite() & (score>=0) & (score<=1)).all(),"Invalid localization score")
            unseen += (known & ~present).sum()
            aps.append(_macro_ap(score,known,y))
            indices.extend(labels)
            progress.add(len(indices)+skipped[0]-progress.done)
    ap = torch.cat(aps).cpu().numpy() if aps else np.empty(0,dtype=np.float64)
    if len(indices)+skipped[0] != len(ids):
        raise RuntimeError("Root window coverage mismatch")
    _write(path,ids=ids,rankable=np.asarray(indices,dtype=np.int64),ap=ap,unseen=int(unseen))
    progress.add(len(ids)-progress.done,force=True)


@torch.inference_mode()
def _point_part(net,ds,ids,device,path,budget=6):
    scores, labels, counts = [], [], []
    progress = _Progress(path,len(ids))
    for records in _prefetch(_parent_inputs(ds,ids,budget)):
        t,n = records[0][0].shape
        values, targets = validation_parent(net,records,window_batch=_parent_window_batch(t,n,budget))
        scores.append(values)
        labels.append(targets)
        counts.extend([int(k.sum()) for _,_,k in records])
        progress.add(len(records))
    score = torch.cat(scores).cpu().numpy() if scores else np.empty(0,dtype=np.float64)
    label = torch.cat(labels).cpu().numpy() if labels else np.empty(0,dtype=bool)
    if score.shape != label.shape or len(score) != sum(counts) or len(counts) != len(ids):
        raise RuntimeError("Parent point coverage mismatch")
    _write(path,ids=ids,known=len(score),scores=score,labels=label)
    progress.add(0,force=True)


def _merge(stage,paths,order):
    ids, a, b = [], [], []
    unseen = known = 0
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            ids.append(data["ids"])
            if stage == "root":
                a.append(data["ap"])
                b.append(data["rankable"])
                unseen += int(data["unseen"])
            else:
                a.append(data["scores"])
                b.append(data["labels"])
                known += int(data["known"])
    if not np.array_equal(np.sort(np.concatenate(ids)),np.sort(order)):
        raise RuntimeError(f"Duplicate or missing validation indices for {stage}")
    first, second = np.concatenate(a), np.concatenate(b)
    if first.shape != second.shape or not first.size or not np.isfinite(first).all():
        raise RuntimeError(f"Invalid {stage} selection payload")
    if stage == "root":
        if len(np.unique(second)) != len(second) or not np.isin(second,order).all():
            raise RuntimeError("Unexpected rankable validation windows")
        return dict(root_map=float(first[np.argsort(second)].mean()),root_windows=len(order),
                    root_rankable=len(first),root_unseen=unseen)
    ap = average_precision(first,second)
    if known != len(first) or ap is None:
        raise RuntimeError("Undefined global parent average precision")
    return dict(point_ap=ap,parent_records=len(order),parent_known=known,
                parent_positive=int(second.sum()))


def _run_stage(stage,net,ds,order,device,workdir,rank,world,budgets=None):
    if world > 1:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    paths = [workdir/f"{stage}-{i}.npz" for i in range(world)]
    error = None
    try:
        if stage == "root":
            ids = _part(order,ds.table["n"],ds.table["t"],rank,world,budgets)
            _root_part(net,ds,ids,device,paths[rank],6 if budgets is None else budgets[rank])
        else:
            ids = _part(order,ds.parents["N"],ds.parents["T"],rank,world,budgets,stage="point")
            _point_part(net,ds,ids,device,paths[rank],6 if budgets is None else budgets[rank])
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = [error]*world
    if world > 1:
        dist.all_gather_object(errors,error)
    if any(errors):
        raise RuntimeError("Validation failed. " + " | ".join(filter(None,errors)))
    result = [None, None]
    if rank == 0:
        try:
            report = _merge(stage,paths,order)
            report[stage+"_seconds"] = time.perf_counter()-start
            result[0] = report
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(result,src=0)
    if result[1]:
        raise RuntimeError(result[1])
    return result[0]


def validate(net,ds,device,workdir,*,indices=None,budgets=None):
    """All ranks share a dev dataset, step directory and optional six-rank memory budgets."""
    device = torch.device(device)
    if getattr(ds,"split","validation") != "validation":
        raise ValueError("Only validation data are allowed for model selection")
    workdir = Path(workdir)
    workdir.mkdir(exist_ok=True,parents=True)
    distributed = dist.is_available() and dist.is_initialized()
    rank,world = (dist.get_rank(),dist.get_world_size()) if distributed else (0,1)
    dev = np.asarray(ds.order,dtype=np.int64)
    order = dev if indices is None else np.asarray(indices,dtype=np.int64)
    if (order.ndim != 1 or not len(order) or len(np.unique(order)) != len(order)
            or not np.isin(order,dev).all()):
        raise ValueError("Expected distinct model-selection indices")
    parents = np.arange(len(ds.parents),dtype=np.int64)
    if not len(parents):
        raise ValueError("Missing validation parents")
    training = net.training
    old_tf32 = torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        net.eval()
        report = _run_stage("root",net,ds,order,device,workdir,rank,world,budgets)
        report.update(_run_stage("point",net,ds,parents,device,workdir,rank,world,budgets))
        report["score"] = (report["root_map"]+report["point_ap"])*.5
        if rank == 0:
            atomic_json(workdir/"selection.json",report)
        return report
    finally:
        net.train(training)
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32 = old_tf32
