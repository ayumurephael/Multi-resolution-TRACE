"""Pre-dispatch checks. The actual six-device stress test remains mandatory."""
import json
import math
from pathlib import Path
import subprocess
import sys


def ready(free, timing=None, receipt=None):
    # Allow for DDP, CUDA context and a residual 8 GiB on every device.
    if len(free)!=6 or not all(math.isfinite(x) for x in free):
        return False
    if timing is None:
        a=sorted(free)
        return a[0]>=13.5 and a[1]>=16 and a[3]>=22
    peaks=receipt["cards"] if receipt else timing["peaks"]
    need=[22 if b>=6 else 16 if b==2 else 13.5 for b in timing["budgets"]]
    for row in peaks:
        i=row["rank"]
        need[i]=max(need[i],row["reserved_gib"]+9.5)
    return len(need)==6 and all(x>=y for x,y in zip(free,need))


def main(folder):
    results=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.free",
                                     "--format=csv,noheader,nounits"],text=True)
    rows=[s.split(",") for s in results.splitlines()]
    if any(i!=int(k) or "H100" not in name for i,(k,name,_) in enumerate(rows)):
        return False
    def doc(name):
        path=folder/name
        return json.loads(path.read_bytes()) if path.exists() else None
    return ready([int(m)/1024 for _,_,m in rows],doc("timing.json"),doc("admission.json"))


if __name__=="__main__":
    sys.exit(0 if main(Path(sys.argv[1])) else 1)
