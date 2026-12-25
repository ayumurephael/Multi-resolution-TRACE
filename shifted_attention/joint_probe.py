"""Memory-capped timing diagnostics only. Cannot issue an admission receipt."""
import argparse
from pathlib import Path
import time
import os

import torch
import torch.distributed as dist
from .joint_data import JointData
from .joint_data.storage import PILOT
from .joint_runtime import start, sync, memory, gather, log, new_model, GIB, schedule_budget
from .joint_step import placement, read_step, update


def candidate(ds,step,budgets):
    indices=ds.order[(step-1)*24:step*24]
    shapes=[(int(ds.table["t"][i]),int(ds.table["n"][i])) for i in indices]
    pairs=[tuple(map(int,j)) for j in ds.pairs[step-1]]
    short=ds.short(step)["values"].shape
    from .joint_balance import balanced
    lanes=(balanced if os.getenv("MRTRACE_FAST48")=="1" else placement)(shapes,pairs,short,budgets)
    def size(job):
        if job.kind=="pair":
            _,t,n,_,d=pairs[job.slot]
            return n*(min(2048,t)+min(2048,t//d))
        t,n=short if job.kind=="short" else shapes[job.slot]
        return t*n
    return [max(map(size,lane)) for lane in lanes],step


def main():
    p=argparse.ArgumentParser()
    p.add_argument("release",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--steps",type=int,nargs="+")
    p.add_argument("--repeat",type=int,default=3)
    a=p.parse_args()
    device=start()
    rank=device.index
    try:
        a.dest.mkdir(parents=True,exist_ok=True)
        free=gather(torch.cuda.mem_get_info(device)[0]/GIB)
        budgets=[schedule_budget(f) for f in free]
        ds=JointData(a.release,a.cache,pilot=True)
        order=sorted([candidate(ds,int(s),budgets) for s in PILOT],
                     key=lambda row:max(z/(f-8) for z,f in zip(row[0],free)))
        steps=a.steps or [order[0][1]]
        log(a.dest,"diagnostic",free=free,extra=budgets,steps=steps,smaller=order[:4],
            route=os.environ.get("MRTRACE_ROUTE_REFERENCE","0"))
        model,opt=new_model(device,budgets[rank])
        for i in range(a.repeat):
            for step in steps:
                torch.cuda.reset_peak_memory_stats(device)
                tic=sync(device)
                pack=read_step(ds,step,rank,budgets)
                io=time.monotonic()-tic
                events=[]
                report=update(model,opt,step,pack,device,6,trace=events)
                elapsed=sync(device)-tic
                tasks=[[a,b,round(e.elapsed_time(f),2)]
                       for (a,b,e),(_,_,f) in zip(events,events[1:])]
                stats=gather(dict(memory(device),read_seconds=io,local=len(pack[0]),tasks=tasks))
                log(a.dest,"diagnostic_update",repeat=i,seconds=elapsed,cards=stats,**report)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
