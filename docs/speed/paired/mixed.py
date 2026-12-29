from pathlib import Path
import os, time, sys, torch, numpy as np, pandas as pd, json, hashlib
from TSB_AD.models import MR_TRACE as original
from shifted_attention.evaluation import mr_trace as candidate

torch.manual_seed(17)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.cuda.set_per_process_memory_fraction(
    10 * 2**30 / torch.cuda.get_device_properties(0).total_memory
)


@torch.inference_mode()
def compare():
    choices = {
        "U": [
            "001_NAB",
            "060_WSD",
            "206_SMD",
            "275_IOPS",
            "371_UCR",
            "417_UCR",
            "579_YAHOO",
            "818_Exathlon",
            "849_OPPORTUNI",
        ],
        "M": ["002_MSL", "003_MSL", "005_MSL", "006_MSL", "156_SMAP", "150_SMAP", "193_Exathlon"],
    }
    for task, files in choices.items():
        ref = original.load_reader("cuda", None, task == "U")
        fast = candidate.load_reader("cuda", None, task == "U")
        for i, key in enumerate(files):
            path = next((Path(os.environ["BENCHMARKS"]) / ("TSB-AD-" + task)).glob(key + "*.csv"))
            x = pd.read_csv(path).dropna().values[:, :-1].astype("f")

            def run(o):
                torch.cuda.synchronize()
                t = time.perf_counter()
                v = o.score(x)
                torch.cuda.synchronize()
                return v, time.perf_counter() - t

            if i % 2:
                a, ta = run(ref)
                b, tb = run(fast)
            else:
                b, tb = run(fast)
                a, ta = run(ref)
            d = dict(
                task=task,
                file=path.name,
                t=len(x),
                c=x.shape[1],
                baseline=ta,
                optimized=tb,
                exact=bool(np.array_equal(a, b)),
                max_abs=float(np.max(np.abs(a - b))),
                reference_sha=hashlib.sha256(a.tobytes()).hexdigest(),
                plans=len(fast.plans.graphs),
                disabled=len(fast.plans.disabled),
            )
            print(key, x.shape, ta, tb, d["exact"], d["max_abs"])
            with open(sys.argv[1], "a") as f:
                f.write(json.dumps(d) + "\n")
        del ref, fast
        candidate._load.cache_clear()
        original._load.cache_clear()
        torch.cuda.empty_cache()


compare()
