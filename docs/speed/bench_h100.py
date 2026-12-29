"""Reproduce the two-file H100 comparison against the TSB-AD PR #108 checkout.

Example (use a fresh output path and a dedicated Python process):
  PYTHONPATH=/path/to/TSB-AD CUDA_VISIBLE_DEVICES=0 python bench_h100.py \
    --benchmarks /path/to/benchmarks --time-rcd-u /path/to/pretrain_checkpoint_best_uni.pth \
    --time-rcd-m /path/to/tsb-multi-strict.pth --out timings.jsonl

The benchmark root must contain TSB-AD-U and TSB-AD-M including the development
CSVs below. Point MR_TRACE_WEIGHTS and TSB_AD_SRSA_WEIGHTS at the pinned local
model files for offline runs. Only use trusted Time-RCD checkpoints. The M file
must use the TSB-AD module names (binary_attention_bias.embedding.weight instead
of binary_attention_bias.emd.weight). No sensor values or labels are logged.

Each method has one warm-up (rep=0) and three timed repetitions per shape.
Report medians over reps 1 through 3. Do not combine runs from the same output
path. The script appends a line after each call to preserve partial results.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch


# The two development files are fixed ahead of scoring.
INPUTS = {
    "U": (1, "003_NAB_id_3_WebService_tr_1362_1st_1462.csv",
          "39746eb9f69b47e974f10009ddc12ec9e709a02f73064bf102b381b416159d9c"),
    "M": (19, "040_GHL_id_9_Sensor_tr_50000_1st_92001.csv",
          "c2a0f29c6af262fb16251d4663d5e56ef3dc8085f8a278ca2965e37901230699"),
}


def guard():
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        raise RuntimeError("GPU headroom below limit")


@torch.inference_mode()
def main(args):
    from TSB_AD.models import MR_TRACE as mr
    from TSB_AD.models.SRSA import SRSA
    from TSB_AD.models.Time_RCD import Time_RCD

    torch.manual_seed(2024)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(
        args.cap_gib * (1 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    print(torch.__version__, torch.cuda.get_device_name(0))
    for task, (c, name, expected_hash) in INPUTS.items():
        guard()
        path = args.benchmarks / ("TSB-AD-" + task) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"CSV digest mismatch for {name}")
        a = pd.read_csv(path).dropna().iloc[:, :-1].to_numpy(dtype=np.float64)
        readers = {}
        model = mr.MR_TRACE(device="cuda")
        backbone = mr.load_reader("cuda", None, task == "U")
        readers["MR-TRACE(ZS)"] = (model, backbone.model)
        srsa = SRSA(device="cuda")
        readers["SRSA"] = (srsa, srsa.model)
        tr = Time_RCD(win_size=15000, batch_size=64, device="cuda", input_c=c,
                      checkpoint=str(args.time_rcd_u if c == 1 else args.time_rcd_m))
        readers["Time-RCD"] = (tr, tr.model)
        for length in [2048, 8192]:
            signal = np.ascontiguousarray(a[:length])
            for n in range(4):
                order = list(readers.keys())
                order = order[n % 3:] + order[:n % 3]
                for key in order:
                    guard()
                    obj, net = readers[key]
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    alloc = torch.cuda.memory_allocated()
                    tic = time.perf_counter()
                    y = obj.decision_function(signal)
                    torch.cuda.synchronize()
                    sec = time.perf_counter() - tic
                    if len(y) != length or not np.isfinite(y).all():
                        raise ValueError(f"Invalid output for {task} {key} {length}")
                    row = dict(task=task, source=name, c=c, n=length, method=key,
                               rep=n, seconds=sec,
                               parameters=sum(p.numel() for p in net.parameters()),
                               incremental_peak_mib=(torch.cuda.max_memory_allocated() - alloc) / 2**20,
                               hardware=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                               sha=hashlib.sha256(y.tobytes()).hexdigest())
                    print(task, length, key, n, round(sec, 5), row["parameters"])
                    with args.out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
        del readers, obj, net, srsa, tr, model, backbone
        mr._load.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--time-rcd-u", type=Path, required=True)
    parser.add_argument("--time-rcd-m", type=Path, required=True)
    parser.add_argument("--cap-gib", type=int, choices=(8, 20), default=20,
                        help="CUDA process allocation limit in GiB (default 20)")
    parser.add_argument("--out", type=Path, default=Path("timings.jsonl"))
    main(parser.parse_args())
