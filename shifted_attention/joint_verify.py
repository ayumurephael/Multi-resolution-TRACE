"""Verify a single-rank update against six-card DDP without creating a training artifact."""
import sys
import os
from pathlib import Path
import torch.distributed as dist
from .joint_runtime import start, memory, gather, sync, log, write
from .joint_checks import parity


def main():
    device=start()
    dst=Path(sys.argv[1])
    dst.mkdir(parents=True,exist_ok=True)
    try:
        begin=sync(device)
        report=parity(device)
        report.update(sha=os.getenv("VERIFIED_SHA"),seconds=sync(device)-begin,cards=gather(memory(device)))
        if device.index==0:
            write(dst/"equivalence.json",report)
            log(dst,"equivalence",**report)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
