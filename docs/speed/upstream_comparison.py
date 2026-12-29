"""Compare pinned upstream submissions without executing detector code.

Run with Python 3.10+ and Git. No network access or external packages are needed
if your local TSB-AD checkout has the upstream commit. Optionally verify parameter
counts from trusted local checkpoints with PyTorch via --weights.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess

REV = "4df77fb55fcf71c530e8a91a38840c72f322506d"
URL = f"https://github.com/TheDatumOrg/TSB-AD/blob/{REV}/"
MODELS = {
    "Time_RCD": ("Time-RCD", "58", "Unspecified", "No published Time field"),
    "TiFAD_ZS": ("TiFAD (ZS)", "94", "Unspecified", "Zero-shot"),
    "VETime": ("VETime", "105", "Unspecified", "Zero-shot"),
    "SRSA": ("SRSA", "93", "A100", "Zero-shot"),
    "TiFAD": ("TiFAD", "94", "Unspecified", "Uses training prefix"),
    "xLSTMAD": ("xLSTMAD", "53", "Unspecified", "Includes per-file training"),
}
CHECKS = {
    "pretrain_checkpoint_best_uni.pth": ("be8906c6a62f16cedd8fe0fe48ef11c4363099633ed6ba8780af819337f7ffaa",37056387,35742594),
    "pretrain_checkpoint_best_multi.pth": ("a497ac910f24f8fb347d690a21b60d74bc04785ebc777880553c158dea4434d0",37056515,35742722),
    "srsa-256-step16000.pt": ("7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa",29509059,22413505),
}
def verify_weights(location):
    import torch
    for file,(sha,full,active) in CHECKS.items():
        path=location/file
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError("Unexpected checkpoint " + file)
        tensors=torch.load(path,weights_only=True,map_location="meta")
        if file.startswith("srsa"):
            tensors=tensors["model"]
            dropped=("root_","reconstructor.","mask_embedding")
        else:
            tensors=tensors["model_state_dict"]
            assert tensors.pop("ts_encoder.rope_embedder.inv_freq").numel()==256
            dropped=("reconstruction_head.",)
        assert sum(t.numel() for t in tensors.values())==full
        assert sum(t.numel() for k,t in tensors.items() if not k.startswith(dropped))==active
        print(file,full,active)
def parameter_counts(key,split):
    if key=="Time_RCD":
        d=512
        block=4*d*d+2*d+12*d*d+9*d+(16 if split=="M" else 0)
        active=17*d+8*block+(d+1)*4096+(256+1)*128+(128+1)*2
        full=active+257*1024+1025*1024+1025
        assert (full,active)==CHECKS["pretrain_checkpoint_best_"+("uni" if split=="U" else "multi")+".pth"][1:]
        return active,full
    if key=="SRSA":return 22413505,29509059
    return None,None
def output(checkout,out):
    def read(path):
        return subprocess.check_output(["git","-C",str(checkout),"show",REV+":"+path])
    def table(raw):
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    records=[]
    board=read("docs/static/leaderboard/TSB-AD-updated.html").decode()
    for split,size,prefix in (("U",350,"Uni"),("M",180,"Multi")):
        filenames={r["file_name"] for r in table(read(f"Datasets/File_List/TSB-AD-{split}-Eva.csv"))}
        assert len(filenames)==size
        for key,(name,pr,device,note) in MODELS.items():
            if key=="SRSA" and split=="U":continue
            assert 'data-sort="'+name+'"' in board
            path=f"benchmark_exp/leaderboard_results/{prefix}_{key}.csv"
            raw=read(path)
            rows=table(raw)
            natives={r.get("file") or r["filename"] for r in rows}
            assert len(rows)==size and filenames==natives
            times=[float(row["Time"]) for row in rows if "Time" in row]
            assert (len(times)==size or key=="Time_RCD") and all(math.isfinite(v) and v>0 for v in times)
            n,full=parameter_counts(key,split)
            records.append(dict(detector=name,split=split,files=size,inference_parameters=n,full_parameters=full,
                              approx_full_parameters=8000000 if key.startswith("TiFAD") else None,
                              time_mean_s=statistics.mean(times) if times else None,
                              time_median_s=statistics.median(times) if times else None,device=device,scope=note,
                              source=URL+path,sha256=hashlib.sha256(raw).hexdigest(),
                              submission=f"https://github.com/TheDatumOrg/TSB-AD/pull/{pr}"))
    with (out/"upstream_times.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("Verified",len(records),"method/split pairs")
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout",type=Path,help="Local upstream TSB-AD checkout")
    parser.add_argument("--weights",type=Path,help="Folder holding the three trusted checkpoints for optional verification")
    args=parser.parse_args()
    output(args.checkout,Path(__file__).resolve().parent)
    if args.weights:verify_weights(args.weights)
