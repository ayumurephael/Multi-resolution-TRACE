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
from .evaluation.occupancy import validation_parent
from .joint_data.storage import atomic
from .raw_views import check
from .validation import average_precision


def _part(order, width, length, rank, world):
    """Stripe by width and length, with consecutive indices retained inside ties."""
    ordered = order[np.lexsort((length[order],width[order]))]
    return ordered[rank::world]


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


def _root_inputs(ds, ids, skipped):
    """Do not run the model for sets whose AP is undefined. Labels never reach forward."""
    pending = defaultdict(list)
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
        # Limit padding to one small bin and never mix widths. Pad rows,
        # timestamps and observations explicitly; raw storage stays fp64.
        upper = (t+63)//64*64
        key = n, upper
        pending[key].append((int(idx),sample,known,y))
        if len(pending[key]) >= max(1,min(32,131072//(n*upper))):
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


def _parent_inputs(ds, ids):
    pending = defaultdict(list)
    for idx in ids:
        t, n = int(ds.parents["T"][idx]), int(ds.parents["N"][idx])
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
        if len(pending[key]) >= max(1,min(8,8388608//(t*n))):
            yield pending.pop(key)
    yield from pending.values()


def _write(path, **fields):
    with atomic(path) as f:
        np.savez(f, **fields)


@torch.inference_mode()
def _root_part(net,ds,ids,device,path):
    indices, aps = [], []
    skipped = [0]
    progress = _Progress(path,len(ids))
    unseen = torch.zeros((),dtype=torch.long,device=device)
    bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=bf16):
        for labels,cpu in _prefetch(_root_inputs(ds,ids,skipped)):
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
def _point_part(net,ds,ids,device,path):
    scores, labels, counts = [], [], []
    progress = _Progress(path,len(ids))
    for records in _prefetch(_parent_inputs(ds,ids)):
        values, targets = validation_parent(net,records)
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


def _run_stage(stage,net,ds,order,device,workdir,rank,world):
    if world > 1:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    paths = [workdir/f"{stage}-{i}.npz" for i in range(world)]
    error = None
    try:
        if stage == "root":
            ids = _part(order,ds.table["n"],ds.table["t"],rank,world)
            _root_part(net,ds,ids,device,paths[rank])
        else:
            ids = _part(order,ds.parents["N"],ds.parents["T"],rank,world)
            _point_part(net,ds,ids,device,paths[rank])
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


def validate(net,ds,device,workdir,*,indices=None):
    """All ranks call with the identical dev dataset and step directory."""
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
        report = _run_stage("root",net,ds,order,device,workdir,rank,world)
        report.update(_run_stage("point",net,ds,parents,device,workdir,rank,world))
        report["score"] = (report["root_map"]+report["point_ap"])*.5
        if rank == 0:
            atomic_json(workdir/"selection.json",report)
        return report
    finally:
        net.train(training)
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32 = old_tf32
