"""Qualify six asymmetric H100 memory envelopes and the complete immutable 30k sampler."""
import argparse
from collections import Counter
from datetime import timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from shifted_attention.config import TraceConfig, MultiResolutionConfig, GainMultiResolutionConfig
from shifted_attention.data import Corpus, atomic_json
from shifted_attention.model import SRSAACER
from shifted_attention.train import RankIndices, execution_config
from shifted_attention.view_schedule import make_plan
from shifted_attention.packed_validation import MAX_EVAL_BATCH, probe_sizes, pack_timings, robust_pack_times

# Test each width actually supported, at each memory/activation-policy boundary.
WIDTHS=(1,4,8,16,32,64,128)
LENGTHS=(256,512,1024,2048,4096,8192)

def safe_bounds(rows, kind):
    good={(x["t"],x["n"]):x[kind]["ok"] for x in rows}
    # An accepted envelope must also cover every tested smaller shape inside its rectangle.
    corners=[(t,n) for t in LENGTHS for n in WIDTHS
             if all(good[u,k] for u in LENGTHS for k in WIDTHS if u<=t and k<=n)]
    return [[t,n] for t,n in corners if not any((u>t or k>n) and u>=t and k>=n for u,k in corners)]

def measured_costs(records):
    # Compare only shapes that actually ran on a card. The per-shape median
    # across peers normalizes out different availability of the longest windows.
    for kind,label in (("joint","train"),("eval","eval")):
        by_rank=[{f"{item['t']}:{item['n']}":1000*item[kind]["seconds"]
                  for item in rec["rows"] if item[kind]["ok"]} for rec in records]
        keys=set().union(*(d.keys() for d in by_rank))
        medians={k:float(np.median([d[k] for d in by_rank if k in d])) for k in sorted(keys)}
        if not medians or any(not np.isfinite(v) or v<=0 for v in medians.values()):
            raise ValueError("no valid shape timing")
        raw=[float(np.median([medians[k]/v for k,v in d.items()])) for d in by_rank]
        if any(not np.isfinite(v) or v<=0 for v in raw):
            raise ValueError("rank has no usable measurements")
        for rec,speed in zip(records,raw):
            rec["card"][label+"_speed"]=max(.25,min(1.,speed/max(raw)))
            rec["card"][kind+"_ms"]=medians


def qualify_schedule(table,cfg,cards):
    budget=30000*24
    source=RankIndices(table,17,budget,0,0,6,4,balance=True,config=cfg,microbatch=1,view_policy={"cards":cards})
    digest=hashlib.sha256()
    histogram=Counter()
    counts=np.zeros(6,dtype=np.int64)
    minimum=np.full(6,30);maximum=np.zeros(6,dtype=np.int64)
    start=time.monotonic()
    for _,(ordinal,block) in zip(range(30000),source.blocks()):
        try: phase,groups=make_plan(table,block,cfg,cards)
        except RuntimeError as exc:
            shapes=[(int(r["t"]),int(r["n"])) for r in table[block]]
            raise RuntimeError(f"No complete six-rank placement at step {ordinal//24+1}, shapes={shapes}") from exc
        histogram[phase]+=1
        step_counts=np.array(list(map(len,groups)))
        if step_counts.min()<1:raise RuntimeError("empty rank in six-GPU plan")
        counts+=step_counts
        minimum=np.minimum(minimum,step_counts)
        maximum=np.maximum(maximum,step_counts)
        jobs=[job for group in groups for job in group]
        for kinds in (("joint","clean"),("joint","masked")):
            assert sorted(i for i,k in jobs if k in kinds)==list(range(24))
        digest.update(np.asarray(block,dtype="<u4").tobytes())
    return dict(updates=sum(histogram.values()),windows=budget,seed=17,canonical_sha256=digest.hexdigest(),
                phases=histogram,tasks_by_rank=counts.tolist(),min_tasks=minimum.tolist(),
                max_tasks=maximum.tolist(),seconds=time.monotonic()-start)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--gru-precision",required=True)
    parser.add_argument("--architecture-id",default=TraceConfig.expected_architecture,
                        choices=(TraceConfig.expected_architecture,MultiResolutionConfig.expected_architecture,GainMultiResolutionConfig.expected_architecture))
    args=parser.parse_args()
    if args.policy.exists():raise FileExistsError(args.policy)
    rank=int(os.environ["LOCAL_RANK"]); device=torch.device("cuda",rank)
    torch.cuda.set_device(device);dist.init_process_group("nccl",device_id=device,timeout=timedelta(hours=2))
    prop=torch.cuda.get_device_properties(device)
    if dist.get_world_size()!=6 or 'H100' not in prop.name:raise RuntimeError("Need six H100 GPUs")
    uuid="GPU-"+str(prop.uuid).lower().removeprefix("gpu-")
    sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    free,total=torch.cuda.mem_get_info(device)
    gain=args.architecture_id==GainMultiResolutionConfig.expected_architecture
    if gain:
        torch.backends.cuda.matmul.allow_tf32=False
    cap=int((free/2**20-(1280 if gain else 768))//1024)
    if cap<3:raise RuntimeError(f"insufficient free memory on rank {rank}: {free//2**20} MiB")
    torch.cuda.set_per_process_memory_fraction(cap*2**30/total,device)
    extra=20 if cap>=40 else 12 if cap>=24 else 6 if cap>=14 else 2 if cap>=5 else 0
    if gain and cap >= 60:
        extra=44
    elif gain and cap < 5:
        extra=0
    torch.manual_seed(17)
    cls=MultiResolutionConfig if args.architecture_id==MultiResolutionConfig.expected_architecture else TraceConfig
    if gain:cls=GainMultiResolutionConfig
    profile="gw-srsa-tiled-v2" if gain else "adaptive-lag-v1"
    cfg=execution_config(cls(gru_precision=args.gru_precision),profile)
    model=SRSAACER(cfg,activation_extra_gib=extra,execution_profile=profile).to(device)
    net=DDP(model,device_ids=[rank],broadcast_buffers=False)
    opt=torch.optim.AdamW(model.decay_parameter_groups(.05),lr=3e-4,betas=(.9,.95))
    def probe(module,t,n,what,b=1):
        x=torch.randn(b,t,n,device=device,dtype=torch.float64 if gain else torch.float32)
        obs=torch.ones_like(x,dtype=torch.bool);row=obs[:,:,0];cv=obs[:,0,:]
        tm=torch.arange(t,device=device,dtype=torch.float64)[None].expand(b,-1)
        sel=torch.rand(b,n,t//8,device=device)<.15;sel[:,:,0]=False;sel[:,:,-1]=True
        training=what!="eval"
        opt.zero_grad(set_to_none=False)
        model.train(training)
        with torch.set_grad_enabled(training),torch.autocast("cuda",dtype=torch.bfloat16,enabled=training or not gain):
            out=module(x,obs,tm,cv,row,reconstruction_mask=sel if what in ("joint","masked") else None,reconstruction_only=what=="masked")
            loss=x.new_zeros(())
            if what!="masked":
                if isinstance(cfg,MultiResolutionConfig):
                    for key in ("anomaly_logits","root_logits"):
                        logits=out[key].float()
                        target=(torch.arange(logits.shape[-1],device=device)[None]%7==0).float().expand_as(logits)
                        term=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
                        if gain and key=="root_logits":
                            first=torch.nn.functional.binary_cross_entropy_with_logits(out["root_first_logits"].float(),target)
                            term=(term+cfg.root_aux_weight*first)/(1+cfg.root_aux_weight)
                        loss=loss+term
                else:
                    loss=out["anomaly_logits"].float().mean()+out["root_logits"].float().mean()
            if what in ("joint","masked"):loss=loss+out["reconstruction_sse"]/((8*sel.sum()).clamp_min(1))
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        elif not torch.isfinite(loss):raise FloatingPointError("nonfinite validation output")
        torch.cuda.synchronize(device)
    # Build actual reducer buckets and persistent optimizer/gradient storage. Shape probes
    # use the same module locally: OOM on one physical GPU must not strand peers in NCCL.
    for _ in range(3):probe(net,128,4,"joint")
    # Warm additional sort/scan and sequence-size specializations. Keep
    # compilation outside measurements used to place work every update.
    if gain:
        for width in (1,8,16,32,64,128):
            if cap >= 14 or width <= 32:
                probe(model,128,width,"joint")
    def attempt(t,n,kind,b=1):
        # For memory-limited shared GPUs avoid speculative large allocations.
        # Only the empirically successful rectangles can be scheduled there.
        if gain and cap < 14 and t*n > (65_536 if cap>=7 else 32_768 if cap>=5 else 8_192):
            return dict(ok=False,source="outside conservative shared-card probe envelope")
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device);start=time.monotonic()
        try:probe(model,t,n,kind,b)
        except torch.OutOfMemoryError:ok=False
        else:ok=True
        alloc=torch.cuda.max_memory_allocated(device)/2**20
        reserve=torch.cuda.max_memory_reserved(device)/2**20
        if not ok:
            opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        return dict(ok=ok,allocated_mib=alloc,reserved_mib=reserve,seconds=time.monotonic()-start)
    rows=[];peaks=[]
    for t in LENGTHS:
        for n in WIDTHS:
            item={"t":t,"n":n}
            item["joint"]=attempt(t,n,"joint")
            for kind in ("clean","masked"):
                if item["joint"]["ok"]:
                    # Simultaneous full dual-view graphs include both separate task graphs.
                    item[kind]=dict(item["joint"],source="covered by complete joint update")
                else:item[kind]=attempt(t,n,kind)
            item["eval"]=attempt(t,n,"eval")
            if gain and item["eval"]["ok"]:
                item["eval_packs"]={}
                for b in probe_sizes(t,n,cap):
                    obs=attempt(t,n,"eval",b)
                    item["eval_packs"][str(b)]=obs
                    if not obs["ok"]:
                        break
                    peaks.append(obs["reserved_mib"])
            rows.append(item)
            peaks.extend(curve["reserved_mib"] for curve in [item["joint"],item["masked"],item["clean"],item["eval"]] if curve["ok"])
            atomic_json(args.policy.parent/f"geometry-rank-{rank}.json",dict(uuid=uuid,cap_gib=cap,rows=rows))
    card=dict(device_uuid=uuid,minimum_free_mib=int(max(peaks))+512,
              evidence=f"TRACE dual-view AdamW, DDP allocated buckets, measured {uuid} at {sha}",
              limits={k:safe_bounds(rows,k) for k in ("joint","clean","masked")},evaluation_limits=safe_bounds(rows,"eval"))
    card["fallback_joint_limits"]=card["limits"]["joint"]
    if gain:
        card["evaluation_packs"]=pack_timings(rows,card)
    rec=dict(rank=rank,uuid=uuid,cap=cap,extra=extra,free_mib=free/2**20,card=card,rows=rows)
    records=[None]*6
    dist.all_gather_object(records,rec)
    if rank==0:
        if gain:
            measured_costs(records)
            from shifted_attention.gw_placement import calibrate
            calibrate(records)
        cards=[r["card"] for r in records]
        if gain:
            robust_pack_times(cards)
        # Eval is only sharded across ranks with measured coverage; no rank truncates its assigned inputs.
        for split in ("validation","test"):
            tab=Corpus(args.dataset/split).table
            for n in np.unique(tab["n"]):
                t=int(np.max(tab["t"][tab["n"]==n]))
                if not any(t<=u and n<=k for c in cards for u,k in c["evaluation_limits"]):
                    raise RuntimeError(f"no evaluation placement for {(t,n)}")
        train=Corpus(args.dataset/"train")
        schedule=qualify_schedule(train.table,cfg,cards)
        if gain and (len(train.table)!=2_016_000 or
                     train.meta["manifest_sha256"]!="8e527773cae64f80dfce9d2269bad4ba8da79831942166640df58f7889cda97d" or
                     schedule["canonical_sha256"]!="bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d"):
            raise RuntimeError("mismatch in immutable release or complete 720k sample prefix")
        atomic_json(args.policy,dict(architecture_id=cfg.architecture_id,normalization_mode=cfg.normalization_mode,
                    execution_profile=profile,train_manifest=train.meta["manifest_sha256"],
                    fusion_mode=getattr(cfg,"fusion_mode",None),
                    gru_precision=cfg.gru_precision,sha=sha,cards=cards,allocator_caps_gib=[v["cap"] for v in records],
                    activation_extra_gib=[v["extra"] for v in records],stress=records,schedule=schedule,eval_batch=MAX_EVAL_BATCH if gain else 1))
    dist.barrier();dist.destroy_process_group()
if __name__=="__main__":main()
