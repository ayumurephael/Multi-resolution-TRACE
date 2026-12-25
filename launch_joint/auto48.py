"""Single-owner admission loop. Only the child process group belongs to this launcher."""
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

from .capacity import ready


def emit(*msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),*msg,flush=True)


def cards():
    query=["nvidia-smi","--query-gpu=index,name,memory.free,utilization.gpu",
           "--format=csv,noheader,nounits"]
    rows=[line.split(",") for line in sp.check_output(query,text=True,timeout=10).splitlines()]
    if len(rows)!=6 or any(int(r[0])!=i or "H100" not in r[1] for i,r in enumerate(rows)):
        raise RuntimeError("Expected six indexed H100s")
    return [int(r[2])/1024 for r in rows],[int(r[3]) for r in rows]


def changed(before,now,age):
    if before is None:
        return True
    old,busy=before
    free,load=now
    # Recheck immediately after substantial capacity returns. Ignore
    # utilization fluctuations for the first three minutes after a probe.
    return (age>=3600 or sum(free)>=sum(old)+6 or min(free)>=min(old)+4 or
            (age>=180 and sum(load)<=sum(busy)-100))


def attempt_dir(out):
    if list(out.glob("attempt-*/production/run.json")) or (out/"production/run.json").exists():
        raise RuntimeError("A formal run already exists. Do not reset its clock")
    number=max([int(p.name[8:]) for p in out.glob("attempt-*") if p.name[8:].isdigit()]+[0])+1
    dest=out/f"attempt-{number:03d}"
    dest.mkdir()
    temp=out/f".next-{os.getpid()}"
    temp.symlink_to(dest.name,target_is_directory=True)
    temp.replace(out/"current-attempt")
    return dest


def remaining(start,now):
    return start+48*3600-now


def supervise(dest,order):
    cmd=["torchrun","--standalone","--nnodes=1","--nproc_per_node=6","-m",
         "shifted_attention.joint_train","fast48","--release",os.environ["OLD"],
         "--cache",os.environ["CACHE"],"--output",str(dest)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(map(str,order)))
    record=dest/"production/run.json"
    end=None
    with (dest/"worker.log").open("ab") as stream:
        proc=sp.Popen(cmd,env=env,stdout=stream,stderr=sp.STDOUT,start_new_session=True)
        try:
            while proc.poll() is None:
                if end is None and record.is_file():
                    start=json.loads(record.read_bytes())["started"]
                    end=time.monotonic()+remaining(start,time.time())
                    emit("Formal 30000-step run started",dest,"deadline Unix",start+172800)
                if end is not None and time.monotonic()>=end-45:
                    emit("Formal deadline guard",dest)
                    return 124
                time.sleep(2)
            return proc.returncode
        finally:
            if proc.poll() is None:
                # Private session only. Never select by username, GPU, or command name.
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()


def verdict(dest,rc):
    if (dest/"production/run.json").exists():
        return "complete" if rc==0 and (dest/"production/complete.json").exists() else "stopped"
    if rc==0:
        if (dest/"not_admitted.json").exists():
            return "forecast"
        receipt=dest/"admission.json"
        if receipt.exists():
            data=json.loads(receipt.read_bytes())
            if not data["passed"]:
                return "forecast" if data["over_48h"] else "memory"
    with (dest/"worker.log").open("rb") as f:
        f.seek(max(0,f.seek(0,2)-131072))
        txt=f.read().decode(errors="replace")
    markers=("headroom violated","Insufficient memory reserve","headroom has decreased",
             "Not enough free memory","free memory too low","Capacity changed during startup",
             "CUDA out of memory","torch.OutOfMemoryError")
    return "memory" if any(s in txt for s in markers) else "error"


def main():
    out=Path(os.environ["OUT"])
    if os.environ.get("MRTRACE_FINISH_STEPS")!="0" or os.environ.get("MRTRACE_FAST48")!="1":
        raise RuntimeError("Use bash launch_joint/node.sh fast48")
    for split in ("train","validation"):
        if not (Path(os.environ["CACHE"])/"plans"/split/"_SUCCESS").is_file():
            raise RuntimeError("Missing sealed "+split+" inputs")
    before=None
    tested=False
    last=last_report=-1e9
    while True:
        try:
            snapshot=cards()
        except (sp.SubprocessError,ValueError) as e:
            emit("Waiting for telemetry",str(e))
            time.sleep(5)
            continue
        free,load=snapshot
        order=sorted(range(6),key=lambda i:-free[i])
        now=time.monotonic()
        if not tested and max(free)>=16:
            emit("CUDA regression suite on card",order[0])
            tests=sorted(map(str,Path("tests").glob("test_joint_*.py")))
            sp.run([sys.executable,"-m","pytest","-p","no:cacheprovider","-q","--tb=short",
                    *tests,"tests/test_occupancy.py","tests/test_acer_slot.py"],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(order[0])),check=True)
            tested=True
            continue
        if tested and ready(free) and changed(before,snapshot,now-last):
            dest=attempt_dir(out)
            emit("Dispatch",dest,"physical GPU order",order,"free GiB",free)
            rc=supervise(dest,order)
            reason=verdict(dest,rc)
            emit("Exit",rc,reason,dest)
            if reason=="complete":
                return 0
            if reason not in ("memory","forecast"):
                return rc or 44
            before=snapshot
            last=time.monotonic()
            last_report=-1e9
        elif now-last_report>=60:
            emit("Polling 6 H100 every 3s", "capacity" if not ready(free) else "load",
                 "free GiB",[round(x,2) for x in free],"utilization",load)
            last_report=now
        time.sleep(3)


if __name__=="__main__":
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    sys.exit(main())
