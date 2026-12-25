"""A.5. One update consumes 24 records, three *pairs* and one independent RCA crop."""
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import math
import os

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from .gw_placement import place
from .joint_pack import pack_small, pack_fast
from .occupancy import training_pair
from .raw_views import reconstruction_count
from .train import learning_rate, masks, masked_bce_sum, reconstruction_coordinates, task_weights


@dataclass(frozen=True)
class Job:
    kind: str
    slot: int
    cost: float


def estimate(t, n, kind):
    """Initial cost in ms, accounting for the three native grids, decoder and masking."""
    p = [(t+8*s-1)//(8*s) for s in (1,8,32)]
    def backbone(q):
        return (54 if n>1 else 16) + n*q*(.014+.000017*q+.000085*n)
    clean = sum(map(backbone,p)) + n*p[0]*.005
    if kind=="tsad":
        return clean
    clean += 34+n*p[0]*(.008+.000018*p[0])
    masked = backbone(p[0])
    return {"clean":clean,"masked":masked,"joint":clean+masked,"short":clean}[kind]


@lru_cache(maxsize=16)
def cards_for(budgets):
    # Retain the original longest-processing-time split policy. The cost prior
    # changes only scheduling, never the sample list or effective denominators.
    return [dict(limits={k:[(8192,128)] for k in ("clean","joint","masked")},
                 train_cost={f"{t}:{n}":estimate(t,n,"joint")*(1.25 if t*n>32768 and b<12 else 1.)
                             for t in (256,512,1024,2048,4096,8192)
                             for n in (1,4,8,16,32,64,128)}) for b in budgets]


def _bounded_main(shapes, budgets):
    """LPT on eligible ranks. A rank can receive its first job in the pair/crop pass."""
    if sum(b>=6 for b in budgets)<3 or sum(b<=1 for b in budgets)>1:
        raise RuntimeError("Need at least three wide ranks and at most one narrow rank")
    caps = [8192*128 if b>=6 else 131072 if b>=2 else 32768 for b in budgets]
    work = []
    for slot,(t,n) in enumerate(shapes):
        if not (0<t<=8192 and 0<n<=128):
            raise ValueError("Primary window outside measured shape range")
        cells = t*n
        kinds = ("clean","masked") if cells>=131072 else ("joint",)
        for kind in kinds:
            work.append((estimate(t,n,kind),cells,slot,kind))
    groups = [[] for _ in budgets]
    load = [0.]*len(budgets)
    for cost,cells,slot,kind in sorted(work,key=lambda row:-row[0]):
        # Same rematerialization penalty as cards_for. Rank breaks exact ties.
        finish,r = min((load[r]+cost*(1.25 if cells>32768 and b<12 else 1.),r)
                       for r,b in enumerate(budgets) if cells<=caps[r])
        groups[r].append(Job(kind,slot,cost))
        load[r] = finish
    return groups,load


def _wide_main(shapes, budgets):
    base = place(shapes,cards_for(tuple(budgets)))
    if base is None:
        raise RuntimeError("No valid six-card placement")
    # Many stress windows can coincide. Never retain two long graphs on the same
    # card simultaneously, even outside the original scheduler's top six.
    groups = []
    for lane in base:
        jobs = []
        for i,kind in lane:
            t,n = shapes[i]
            kinds = ("clean","masked") if kind=="joint" and t*n>=131072 else (kind,)
            jobs.extend(Job(k,i,estimate(t,n,k)) for k in kinds)
        groups.append(jobs)
    return groups,[sum(j.cost for j in lane) for lane in groups]


def placement(shapes, pairs, short_shape, budgets):
    if len(shapes)!=24 or len(budgets)!=6 or len(pairs)!=3:
        raise ValueError("Only the six-card, global-24 recipe is supported")
    bounded = min(budgets)<6
    groups,load = (_bounded_main if bounded else _wide_main)(shapes,budgets)
    def put(job):
        eligible = range(6)
        if bounded and job.kind=="pair":
            _,t,n,_,_ = pairs[job.slot]
            if n*min(t,2048)>32768:
                eligible = [r for r,b in enumerate(budgets) if b>=2]
        r = min(eligible,key=lambda x:(load[x]+job.cost,x))
        groups[r].append(job)
        load[r] += job.cost
    extras = []
    for i,(_,t,n,k,d) in enumerate(pairs):
        cost = estimate(min(2048,t),n,"tsad")+estimate(min(2048,math.ceil(t/d)),n,"tsad")
        extras.append(Job("pair",i,cost))
    for job in sorted(extras,key=lambda j:-j.cost):
        put(job)
    put(Job("short",0,estimate(*short_shape,"short")))
    # Primary jobs fill at least three wide lanes or their eligible substitutes.
    # Every pair can fill a still-empty non-narrow lane. The crop fits any rank.
    if not all(groups):
        raise RuntimeError("Every rank must receive a real task before DDP synchronization")
    return groups


def batch_of(row):
    keys = ("values","time","observed","channel_valid","row_valid","R","R_known","E",
            "Y","Y_known","reference","reference_observed","canonical_channel_id")
    x = {k:torch.as_tensor(row[k]).unsqueeze(0) for k in keys if k in row and row[k] is not None}
    if x["values"].dtype!=torch.float64:
        raise ValueError("Raw replay must enter the normalizer before any quantization")
    x.setdefault("row_valid", torch.ones_like(x["time"],dtype=torch.bool))
    return x


def prepare_primary(row, kind, uid, seed):
    b = batch_of(row)
    counts = torch.zeros(3,dtype=torch.int64)
    if kind!="masked":
        b["rca"],b["ad"]=masks(b)
        counts[0]=b["rca"].sum()
        counts[1]=b["ad"].sum()
    if kind!="clean":
        b["selected"],_=reconstruction_coordinates(b,8,seed,[0],[uid])
        counts[2]=reconstruction_count(b,b["selected"])
    return b,counts


def read_step(ds,step,rank,budgets,*,stress=False):
    indices = ds.stress_indices if stress else ds.order[(step-1)*24:step*24]
    pairs = ([(int(pid),65536,128,127,d) for pid,d in zip(ds.stress_parents,(2,8,32))]
             if stress else [tuple(map(int,v)) for v in ds.pairs[step-1]])
    shapes = [(int(ds.table["t"][i]),int(ds.table["n"][i])) for i in indices]
    crop = ds.crops[step-1]
    short_shape = (int(crop["end"]-crop["begin"]),int(ds.table["n"][crop["old_index"]]))
    fast = os.getenv("MRTRACE_FAST48")=="1"
    if fast:
        from .joint_balance import balanced
        groups = balanced(shapes,pairs,short_shape,budgets)
    else:
        groups = placement(shapes,pairs,short_shape,budgets)
    work = []
    local = torch.zeros(3,dtype=torch.int64)
    for j in groups[rank]:
        if j.kind=="pair":
            pid,t,n,k,d = pairs[j.slot]
            item = ds.parent_lazy(pid)
            if tuple(item["values"].shape)!=(t,n):
                raise ValueError("Pair schedule and parent disagree")
            b = {key:item[key] for key in ("values","Y","Y_known")}
            b.update(d=d,k=k)
        elif j.kind=="short":
            b = batch_of(ds.short(step))
            b["rca"] = b["channel_valid"] & b["R_known"] & b["E"] & (
                b["observed"] & b["row_valid"][:,:,None]).any(1)
        else:
            i = int(indices[j.slot])
            uid = int(bytes(ds.table["id"][i]),16)
            b,c = prepare_primary(ds[i],j.kind,uid,17)
            local += c
        work.append((j.kind,b))
    pack = pack_fast if fast else pack_small
    return pack(work,budgets[rank]),local,[[[j.kind,j.slot] for j in lane] for lane in groups]


def root_numerator(out,b,cfg):
    z = out["root_round_logits"]
    if cfg.rca_training=="last":
        z=z[:,-1:]
    return masked_bce_sum(z,b["R"][:,None,:].expand_as(z),
                          b["rca"][:,None,:].expand_as(z))/z.size(1)


class Objective(nn.Module):
    """One DDP forward per atomic microtask, including both paths of a pair."""
    def __init__(self,net):
        super().__init__()
        self.net=net

    def forward(self,kind,b,weights,world,connect=False):
        net=self.net
        device=weights.device
        log=torch.zeros(8,device=device,dtype=torch.float64)
        if kind=="pair":
            v=training_pair(net,**b)
            loss=world*(.25/3)*v
            log[3]=v.detach()
        else:
            b={k:t.to(device,non_blocking=True) for k,t in b.items()}
            ref = None
            if kind=="short" and b.get("reference") is not None and b["reference"].size(1):
                ref={"reference":b["reference"],"reference_observed":b["reference_observed"]}
            out=net(b["values"],b["observed"],b["time"],b["channel_valid"],b["row_valid"],
                    reconstruction_mask=b.get("selected"),reconstruction_only=kind=="masked",
                    tasks="rca" if kind=="short" else "both",view=ref)
            if kind=="short":
                n=b["rca"].sum()
                v=root_numerator(out,b,net.config)/n.clamp_min(1)
                loss=world*.25*v
                log[4],log[6]=v.detach(),n
            else:
                loss=weights.new_zeros(())
                if kind!="masked":
                    r=root_numerator(out,b,net.config)
                    y=masked_bce_sum(out["anomaly_logits"],b["Y"],b["ad"])
                    log[0],log[1]=r.detach(),y.detach()
                    loss=loss+r*weights[0]+y*weights[1]
                if kind!="clean":
                    s=out["reconstruction_sse"]
                    loss=loss+s*weights[2]
                    log[2],log[5]=s.detach(),out["reconstruction_count"]
        if connect:
            # Each parameter must participate on the final synchronized graph.
            loss=loss+torch.stack([p.reshape(-1)[0] for p in net.parameters() if p.requires_grad]).sum()*0.
        log[7]=loss.detach()/world
        return loss,log


def update(module,opt,step,bundle,device,world,*,inspect=None,amp=True,trace=None):
    items,local,_=bundle
    counts=local.to(device)
    if world>1:
        dist.all_reduce(counts)
    weights=task_weights(counts,world)
    opt.zero_grad(set_to_none=True)
    totals=torch.zeros(8,device=device,dtype=torch.float64)
    for i,(kind,b) in enumerate(items):
        if trace is not None:
            stamp=torch.cuda.Event(enable_timing=True)
            stamp.record()
            trace.append((kind,list(b["values"].shape),stamp))
        last=i+1==len(items)
        ctx=module.no_sync() if world>1 and not last else nullcontext()
        with ctx:
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
                loss,log=module(kind,b,weights,world,last)
            loss.backward()
            totals+=log
    if trace is not None:
        stamp=torch.cuda.Event(enable_timing=True)
        stamp.record()
        trace.append(("done",[],stamp))
    if world>1:
        dist.all_reduce(totals)
    if inspect is not None:
        inspect()
    lr=learning_rate(step,30000,3000)
    for g in opt.param_groups:
        g["lr"]=lr
    norm=nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
    r,y,s,p,c,m,n,v,a,b,d,gn=torch.cat([totals,counts,norm.view(1)]).tolist()
    if m!=d or a+b+d==0 or not math.isfinite(v):
        raise RuntimeError(f"Invalid update numerator or global denominator at {step}: {counts}, {totals}")
    opt.step()
    return dict(step=step,lr=lr,rca=r/max(a,1),tsad=y/max(b,1),mse=s/max(d,1),
                pair=p/3,short=c,short_count=int(n),counts=[int(a),int(b),int(d)],
                numerators=[r,y,s,p,c],loss=v,grad_norm=gn)
