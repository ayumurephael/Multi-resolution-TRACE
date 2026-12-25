"""Six-H100 qualification and admitted 30,000-step run. No evaluation labels in training."""
import argparse
import gc
import math
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import numpy as np
import torch
import torch.distributed as dist

from .joint_data import JointData
from .joint_runtime import (start,sync,git_commit,read,write,digest,gather,log,memory,GIB,
                            new_model,train_contract,snapshot,restore,schedule_budget,certify,
                            hours,WORLD,PILOT_START,STEPS,SELECT,finish_steps)
from .joint_step import read_step,update
from .joint_validation import validate
from .train import publish_checkpoint


def stream(ds,steps,device,budgets):
    # Exactly one thread owns the dataset mappings. Overlap disk/CPU with the previous GPU update.
    rank=device.index
    it=iter(steps)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=deque()
        def submit():
            j=next(it,None)
            if j is not None:
                pending.append((j,pool.submit(read_step,ds,j,rank,budgets)))
        submit()
        submit()
        while pending:
            j,f=pending.popleft()
            batch=f.result()
            submit()
            yield j,batch


def run_stage(model,opt,device,ds,steps,budgets,folder,kind):
    tic=sync(device)
    interval=[]
    for j,pack in stream(ds,steps,device,budgets):
        host=time.monotonic()-tic
        report=update(model,opt,j,pack,device,WORLD)
        end=sync(device)
        elapsed=max(gather(end-tic))
        interval.append(elapsed)
        peaks=gather(memory(device))
        log(folder,kind,**report,seconds=elapsed,input_wait=host,placement=pack[2],cards=peaks)
        if min(x["free_gib"] for x in peaks)<8:
            raise RuntimeError("8 GiB headroom violated")
        tic=end
    return interval


def invariant_state(net,opt):
    return [p.detach().clone() for p in net.parameters()]+[
        x.clone() for group in opt.state.values() for x in group.values() if isinstance(x,torch.Tensor)]


def preflight(args,device,sha,budgets=None):
    folder=args.output
    ds=JointData(args.release,args.cache,pilot=True)
    eq=read(folder/"equivalence.json")
    if eq["sha"]!=sha or eq["gradient_relative_l2"]>=5e-5 or eq["parameter_count"]!=33_166_477:
        raise ValueError("Missing distributed equivalence")
    if budgets is None:
        budgets=gather(schedule_budget(torch.cuda.mem_get_info(device)[0]/GIB))
    times=[]
    minima=[math.inf]*WORLD
    def observe():
        rows=gather(memory(device))
        for i,m in enumerate(rows):
            minima[i]=min(minima[i],m["free_gib"])
        if min(minima)<8:
            raise RuntimeError("Insufficient memory reserve")
        return rows
    log(folder,"pilot_start",sha=sha,extra=budgets,data=ds.hashes)
    # Allocate a fresh optimizer and reset seed for each section. Keep GPU/JIT caches warm.
    for k,steps in enumerate([range(1,9)]+[range(s,s+32) for s in PILOT_START]):
        if k:
            del model,opt
            gc.collect()
        model,opt=new_model(device,budgets[device.index])
        interval=run_stage(model,opt,device,ds,steps,budgets,folder,"timed" if k else "warmup")
        if k:
            times.extend(interval)
        observe()
    avg=float(np.mean(times))
    log(folder,"timing",mean=avg,p95=float(np.quantile(times,.95)),lower_hours=hours(avg,0,0))
    if hours(avg,0,0)>48 and not finish_steps():
        if not device.index:
            write(folder/"not_admitted.json",dict(reason="step_time",mean=avg,hours_min=hours(avg,0,0)))
        return False
    # The stress update contains 24 complete old windows and three 65536 x 128 parents.
    # Use a genuine crop, never a fabricated all-known shortcut.
    pack=read_step(ds,1,device.index,budgets,stress=True)
    info=update(model,opt,1,pack,device,WORLD)
    observe_rows=observe()
    for r,row in enumerate(observe_rows):
        row["free_gib"]=min(row["free_gib"],minima[r])
    log(folder,"stress",**info,cards=observe_rows,placement=pack[2])
    if not device.index:
        write(folder/"timing.json",dict(sha=sha,times=times,peaks=observe_rows,budgets=budgets,
                                        data=ds.hashes,parity=digest(folder/"equivalence.json")))
    return True


def complete_gate(args,device,sha,ds,val):
    f=args.output
    timing=read(f/"timing.json")
    if (timing["sha"]!=sha or timing["data"]!=JointData(args.release,args.cache,pilot=True).hashes or
            timing["parity"]!=digest(f/"equivalence.json")):
        raise ValueError("Stale timing evidence")
    budgets=timing["budgets"]
    contract=train_contract(sha,ds,val,budgets)
    model,opt=new_model(device,budgets[device.index])
    pack=read_step(ds,1,device.index,budgets)
    update(model,opt,1,pack,device,WORLD)
    net=model.module.net
    cost=snapshot(f/"save-probe.pt",net,opt,contract,1,None,device)
    before=invariant_state(net,opt)
    with torch.no_grad():
        next(net.parameters()).zero_()
    if restore(f/"save-probe.pt",net,opt,contract,device)!=(1,None):
        raise RuntimeError("Invalid resume cursor")
    after=invariant_state(net,opt)
    if len(after)!=len(before) or not all(torch.equal(a,b) for a,b in zip(before,after)):
        raise ValueError("State round trip failed")
    del before,after
    opt.zero_grad(set_to_none=True)
    del opt
    report=validate(net,val,device,f/"selection-probe",budgets=budgets)
    peaks=gather(memory(device))
    for peak,old in zip(peaks,timing["peaks"]):
        for key in ("allocated_gib","reserved_gib"):
            peak[key]=max(peak[key],old[key])
        peak["free_gib"]=min(peak["free_gib"],old["free_gib"])
    receipt=certify(timing["times"],peaks,report,max(gather(cost)),finish=finish_steps())
    if not device.index:
        receipt.update(contract=contract,timing_sha=digest(f/"timing.json"))
        write(f/"admission.json",receipt)
        log(f,"qualification",**receipt)


def formal(args,device,sha,ds,val):
    folder=args.output
    receipt=read(folder/"admission.json")
    budgets=receipt["contract"]["budgets"]
    contract=train_contract(sha,ds,val,budgets)
    timing=read(folder/"timing.json")
    check=certify(timing["times"],receipt["cards"],receipt["selection"],receipt["save_seconds"],
                  finish=finish_steps())
    if (not receipt["passed"] or receipt["timing_sha"]!=digest(folder/"timing.json") or
            contract!=receipt["contract"] or not check["passed"] or timing["sha"]!=sha):
        raise RuntimeError("Formal run lacks a valid admission for this data and commit")
    # A resident group can reuse its own inactive allocator blocks. Account for
    # allocated blocks exactly once even when qualification and training share a PID.
    capacity=torch.cuda.mem_get_info(device)[0]+torch.cuda.memory_reserved(device)
    if min(gather(capacity/GIB-receipt["cards"][device.index]["reserved_gib"]))<8:
        raise RuntimeError("GPU headroom has decreased since admission")
    out=folder/"production"
    out.mkdir(parents=True,exist_ok=True)
    model,opt=new_model(device,budgets[device.index])
    net=model.module.net
    best=None
    done=0
    if args.resume:
        done,best=restore(args.resume,net,opt,contract,device)
        if args.resume.resolve().parent!=out.resolve():
            raise ValueError("Resume only a formal snapshot")
    elif any(gather((out/"run.json").exists())):
        raise RuntimeError("Run already exists. Resume from a saved formal step explicitly")
    if not device.index and not done:
        write(out/"run.json",dict(contract=contract,admission=digest(folder/"admission.json"),
                                  started=time.time(),parameter_count=sum(p.numel() for p in net.parameters())))
    dist.barrier()
    log(out,"start",sha=sha,cursor=done,forecast=receipt["hours"])
    tic=sync(device)
    start_wall=read(out/"run.json")["started"]
    limit=math.inf if finish_steps() else 47.9*3600
    if math.isfinite(limit) and os.name=="posix":
        # Kernel deadline also covers a blocked Python thread or NCCL wait.
        import signal
        remaining=start_wall+48*3600-30-time.time()
        if remaining<=0:
            raise RuntimeError("Formal training deadline already elapsed")
        signal.signal(signal.SIGALRM,signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL,remaining)
    last_save=done
    history=deque(maxlen=200)
    for j,pack in stream(ds,range(done+1,STEPS+1),device,budgets):
        report=update(model,opt,j,pack,device,WORLD)
        elapsed=time.monotonic()-tic
        history.append(elapsed)
        if j%25==0 or j<=5:
            log(out,"update",**report,seconds=float(np.mean(history)),cards=gather(memory(device)))
        if device.index==0:
            with (out/"assignments.jsonl").open("a",encoding="utf8") as stream_out:
                import json
                stream_out.write(json.dumps([j,pack[2]],separators=(",",":"))+"\n")
        winner=False
        # Preserve a resumable update before running out of time inside a validation.
        # The external deadline is independent of the NCCL group.
        select_cost=sum(receipt["selection"][k] for k in ("point_seconds","root_seconds"))
        if j+1 in SELECT and any(gather(time.time()-start_wall+1.1*select_cost>limit)):
            path=out/f"step-{j:06d}.pt"
            snapshot(path,net,opt,contract,j,best,device)
            if not device.index:
                publish_checkpoint(path,out/"last.pt")
            log(out,"time_limit_pause",step=j,resume_from=j)
            return
        if j in SELECT:
            metrics=validate(net,val,device,out/f"selection-{j:06d}",budgets=budgets)
            if best is None or metrics["score"]>best["score"]:
                best=dict(step=j,score=metrics["score"])
                winner=True
            log(out,"selection",step=j,**metrics,best=best)
        # All ranks agree on a hard time stop. Preserve a resumable checkpoint.
        stop=False
        if math.isfinite(limit):
            flag=torch.tensor([int(time.time()-start_wall>limit)],dtype=torch.int32,device=device)
            dist.all_reduce(flag,op=dist.ReduceOp.MAX)
            stop=bool(flag.item())
        if j%1000==0 or stop:
            path=out/f"step-{j:06d}.pt"
            seconds=snapshot(path,net,opt,contract,j,best,device)
            if not device.index:
                publish_checkpoint(path,out/"last.pt")
                if winner:
                    publish_checkpoint(path,out/"best.pt")
                write(out/"state.json",dict(step=j,best=best,snapshot=path.name,sha=sha))
            log(out,"save",step=j,seconds=seconds,best=best)
            last_save=j
        if stop and j<STEPS:
            log(out,"time_limit_pause",step=j,resume_from=last_save)
            return
        tic=time.monotonic()
    if not device.index:
        write(out/"complete.json",dict(step=STEPS,best=best,sha=sha,hours=(time.time()-start_wall)/3600))


def fast48(args,dev,sha):
    """One group, fresh model/optimizer per stage, all admission gates intact."""
    from .joint_checks import parity
    if finish_steps() or os.getenv("MRTRACE_FAST48")!="1" or args.resume:
        raise ValueError("fast48 requires the strict launcher and a new attempt")
    free=gather(torch.cuda.mem_get_info(dev)[0]/GIB)
    budgets=[schedule_budget(x) for x in free]
    if sum(b>=6 for b in budgets)<3 or sum(b<=1 for b in budgets)>1:
        raise RuntimeError("Capacity changed during startup")
    begin=sync(dev)
    report=parity(dev)
    report.update(sha=sha,seconds=sync(dev)-begin,cards=gather(memory(dev)),budgets=budgets)
    if not dev.index:
        write(args.output/"equivalence.json",report)
        log(args.output,"equivalence",**report)
    gc.collect()
    sync(dev)
    if not preflight(args,dev,sha,budgets):
        return
    gc.collect()
    sync(dev)
    ds=JointData(args.release,args.cache)
    val=JointData(args.release,args.cache,split="validation")
    if ds.count!=720000 or len(val.order)!=168000:
        raise ValueError("Unexpected training or selection population")
    complete_gate(args,dev,sha,ds,val)
    gc.collect()
    sync(dev)
    if read(args.output/"admission.json")["passed"]:
        formal(args,dev,sha,ds,val)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["pilot","qualify","train","fast48"])
    for key in ("release","cache","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--resume",type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    sha=git_commit()
    dev=start()
    try:
        if args.phase=="fast48":
            fast48(args,dev,sha)
        elif args.phase=="pilot":
            preflight(args,dev,sha)
        else:
            ds=JointData(args.release,args.cache)
            val=JointData(args.release,args.cache,split="validation")
            if ds.count!=720000 or len(val.order)!=168000:
                raise ValueError("Unexpected training or selection population")
            (complete_gate if args.phase=="qualify" else formal)(args,dev,sha,ds,val)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
