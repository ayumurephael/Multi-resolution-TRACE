"""Distributed state, reproducible checkpoints and conservative resource accounting."""
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
import json
import math
import os
import random
import subprocess
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import JointConfig
from .model import SRSAACER
from .joint_checks import PROFILE
from .joint_step import Objective
from .joint_data.storage import read, write, digest
from .train import execution_config, save_checkpoint

GIB = 1<<30
WORLD = 6
STEPS = 30000
SELECT = (8000,16000,24000,30000)
PILOT_START = (1,14985,29969)


def finish_steps():
    flag=os.getenv("MRTRACE_FINISH_STEPS","0")
    if flag not in ("0","1"):
        raise ValueError("MRTRACE_FINISH_STEPS must be 0 or 1")
    return flag=="1"


def seed_all():
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.cuda.manual_seed(17)


def start():
    r=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(r)
    device=torch.device("cuda",r)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if "H100" not in torch.cuda.get_device_name(device) or torch.cuda.device_count()!=6:
        raise RuntimeError("The launch requires six visible H100s")
    dist.init_process_group("nccl",device_id=device,timeout=timedelta(minutes=90))
    if dist.get_world_size()!=WORLD or r!=dist.get_rank():
        raise ValueError("Only single-node six-card DDP is supported")
    dist.barrier()
    free,total=torch.cuda.mem_get_info(device)
    if free < 10*GIB:
        raise RuntimeError(f"GPU {r} free memory too low {free/GIB:.2f} GiB")
    torch.cuda.set_per_process_memory_fraction(min(1.,(free-8.15*GIB)/total),device)
    seed_all()
    return device


def gather(x):
    out=[None]*WORLD
    dist.all_gather_object(out,x)
    return out


def sync(device):
    torch.cuda.synchronize(device)
    dist.barrier()
    torch.cuda.synchronize(device)
    return time.monotonic()


def log(directory,kind,**row):
    if dist.get_rank()==0:
        line=json.dumps(dict(unix=time.time(),kind=kind,**row),allow_nan=False)
        with (directory/"progress.jsonl").open("a",encoding="utf-8") as f:
            f.write(line+"\n")
        print(line,flush=True)


def git_commit():
    def git(*a):
        return subprocess.check_output(["git",*a],text=True).strip()
    sha=git("rev-parse","HEAD")
    if git("status","--porcelain","--untracked-files=normal") or sha!=os.environ.get("VERIFIED_SHA"):
        raise RuntimeError("Run from an unmodified, SHA-verified deployment")
    return sha


def train_contract(sha,ds,val,budgets):
    cfg=execution_config(JointConfig(),PROFILE)
    return dict(sha=sha,model_config=asdict(cfg),loss_version=cfg.joint_loss_version,
                decoder_version=cfg.decoder_version,seed=17,steps=STEPS,world=WORLD,
                batch=24,pairs=3,crops=1,select=list(SELECT),data=ds.hashes,validation=val.hashes,
                budgets=budgets,execution=PROFILE,torch=str(torch.__version__),
                layout="balanced-pack4" if os.getenv("MRTRACE_FAST48")=="1" else "legacy",
                visible_devices=os.getenv("CUDA_VISIBLE_DEVICES",""),
                cuda=torch.version.cuda,tf32=False,amp="bf16",init="scratch",
                routing=os.environ.get("MRTRACE_ROUTE_REFERENCE","0"),
                duration_policy="finish_30000" if finish_steps() else "limit_48h")


def new_model(device,budget):
    seed_all()
    cfg=execution_config(JointConfig(),PROFILE)
    net=SRSAACER(cfg,activation_extra_gib=budget,execution_profile=PROFILE).to(device)
    if sum(p.numel() for p in net.parameters())!=33_166_477:
        raise RuntimeError("Unexpected parameter count")
    model=DDP(Objective(net),device_ids=[device.index],broadcast_buffers=False,gradient_as_bucket_view=True)
    opt=torch.optim.AdamW(net.decay_parameter_groups(.05),lr=3e-4,betas=(.9,.95),eps=1e-8,fused=True)
    return model,opt


def snapshot(path,net,opt,contract,step,best,device):
    begin=sync(device)
    cursor=dict(main=24*step,pairs=3*step,crops=step,next_step=step+1)
    state=dict(contract=contract,step=step,best=best,
               positions=[dict(rank=r,**cursor) for r in range(WORLD)])
    save_checkpoint(path,net,opt,state,net.config,device)
    return sync(device)-begin


def restore(path,net,opt,contract,device):
    # Only checkpoints written locally in this run. Never deserialize a third-party optimizer.
    saved=torch.load(path,map_location="cpu",weights_only=False)
    step=saved["step"]
    if (saved["contract"]!=contract or saved["model_config"]!=contract["model_config"] or
            saved["positions"]!=[dict(rank=r,main=24*step,pairs=3*step,crops=step,next_step=step+1)
                                  for r in range(WORLD)] or len(saved["rng"])!=WORLD):
        raise ValueError("Incompatible checkpoint, manifest or cursor")
    net.load_state_dict(saved["model"],strict=True)
    opt.load_state_dict(saved["optimizer"])
    rng=saved["rng"][device.index]
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"],device)
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    return step,saved["best"]


def memory(device):
    free=torch.cuda.mem_get_info(device)[0]/GIB
    reserved=torch.cuda.max_memory_reserved(device)/GIB
    # Also account for allocations released since the high-water mark.
    floor=free+torch.cuda.memory_reserved(device)/GIB-reserved
    return dict(rank=device.index,free_gib=min(free,floor),reserved_gib=reserved,
                allocated_gib=torch.cuda.max_memory_allocated(device)/GIB)


def hours(seconds,base,extra):
    return 1.1*STEPS*seconds/3600+max(8.45,base)+extra


def schedule_budget(free):
    # After NCCL startup. Dispatch limits bound tasks independently of rematerialization.
    if free < 12.0:
        raise RuntimeError("Not enough free memory for a narrow lane")
    if free < 14.5:
        return 1
    if free < 20.5:
        return 2
    return max((b for b in (6,12,20,44) if b<=free-14),default=6)


def certify(timings,peaks,select,save_seconds,*,finish=False):
    x=np.asarray(timings,dtype=float)
    if x.shape!=(96,) or not np.isfinite(x).all() or not (x>0).all():
        raise ValueError("Require 96 timed original updates")
    if (select["root_windows"]!=168000 or select["parent_records"]!=1400 or
            not all(0<=select[k]<=1 for k in ("point_ap","root_map","score"))):
        raise ValueError("Incomplete selection pass")
    if (not all(math.isfinite(t) and t>0 for t in (select["root_seconds"],select["point_seconds"],save_seconds))
            or {x["rank"] for x in peaks}!=set(range(6))
            or any(not all(math.isfinite(x[k]) for k in ("reserved_gib","allocated_gib","free_gib")) for x in peaks)):
        raise ValueError("Invalid per-rank or wall-time measurements")
    base=(len(SELECT)*select["root_seconds"]+30*save_seconds)/3600
    extra=len(SELECT)*select["point_seconds"]/3600
    forecast=hours(float(x.mean()),base,extra)
    passed=(forecast<=48 or finish) and math.isfinite(forecast) and len(peaks)==6 and min(t["free_gib"] for t in peaks)>=8
    return dict(passed=passed,over_48h=forecast>48,finish_steps=finish,
                mean=float(x.mean()),p95=float(np.quantile(x,.95)),cards=peaks,
                base_hours=base,extra_hours=extra,hours=forecast,save_seconds=save_seconds,selection=select)
