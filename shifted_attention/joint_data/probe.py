"""Fast independent replay and deployment preflight. No release writes."""
import argparse
import os
import sys
import json
import tarfile
import platform
from pathlib import Path
import numpy as np


def check(root, src, count=2):
    sys.path.insert(0, str(src.resolve()))
    from sster_data import release, planning, episodes, replacement_plan as rp
    from sster_data.storage import unpack
    print("generator", release.source_hash(), "numpy", np.__version__, "python", platform.python_version(),
          "GP", os.getenv("SSTER_GP_DEVICE", "cpu"), flush=True)
    print("calibration", list(json.loads((root/"calibration.json").read_bytes())), flush=True)
    for name in ["train", "validation", "test"]:
        split = root/name
        print(name, "files", [p.name for p in split.iterdir()][:30], flush=True)
        print(name, "build", sorted(p.name for p in (split/"build").glob("*.npy")), flush=True)
        for n in [1, 128]:
            plan = split/"build"/f"plan-{n}.npy"
            path = split/"private"/f"n{n:03d}-0000000.tar"
            if not path.is_file():
                path = next(path.parent.glob(f"n{n:03d}-*.tar"))
            with tarfile.open(path, "r:") as archive, tarfile.open(split/"shards"/path.name, "r:") as data:
                metas = [json.load(archive.extractfile(k)) for k in archive if k.name.endswith(".replay.json")]
                errors = []
                for i, m in enumerate(metas[:count]):
                    ep = (rp.episode_at(plan,n,m["ticket_serial"]) if name=="train" else
                          planning.Episode(name,n,m["family"],m["ancestor"],m["episode"],m["K"],
                                           m["mode"],tuple(m["focal"]) if m["focal"] else None,m["smoke"]))
                    assert ep.id == m["id"]
                    inp,tgt,_,tr=episodes.realize(ep,m["scale"],m["retry"],audit=True)
                    if i==0 and n==1:
                        print("fields", list(m), list(tr), flush=True)
                    order = np.argsort(m["physical_to_exported"])
                    wrong = {}
                    for suffix,mapping in [("inputs",inp),("targets",tgt)]:
                        a = unpack(data.extractfile(f"{ep.id}.{suffix}.npz").read())
                        for k,v in mapping.items():
                            pred = v if k in ("time","Y","Y_known") else v[...,order]
                            if not np.array_equal(pred,a[k]):
                                wrong[k] = [int((pred!=a[k]).sum()),float(abs(pred.astype(float)-a[k]).max())]
                    if wrong:
                        errors.append((m.get("ticket_serial",i),wrong))
                print(name, n, path.name, "tested", min(count,len(metas)), "mismatches", errors, flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--src",required=True,type=Path)
    p.add_argument("--release",required=True,type=Path)
    p.add_argument("--count",default=2,type=int)
    args=p.parse_args()
    check(args.release,args.src,args.count)