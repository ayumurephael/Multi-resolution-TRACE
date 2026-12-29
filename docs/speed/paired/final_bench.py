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
    for t, name in [("U", "003_NAB"), ("M", "040_GHL")]:
        ref = original.load_reader("cuda", None, t == "U")
        fast = candidate.load_reader("cuda", None, t == "U")
        path = next((Path(os.environ["BENCHMARKS"]) / ("TSB-AD-" + t)).glob(name + "*.csv"))
        x = pd.read_csv(path).dropna().values[:, :-1].copy().astype("d")
        print("begin", name, x.shape)
        for length in [2048, 8192]:
            data = x[:length]

            def run(o, x):
                torch.cuda.synchronize()
                start = time.perf_counter()
                y = o.score(x.astype("f"))
                torch.cuda.synchronize()
                return y, time.perf_counter() - start

            for i in range(6):
                xi = data if i < 5 else data[::-1].copy()
                if i % 2:
                    a, ta = run(ref, xi)
                    b, tb = run(fast, xi)
                else:
                    b, tb = run(fast, xi)
                    a, ta = run(ref, xi)
                diff = np.abs(a - b).max()
                row = dict(
                    task=t,
                    source=path.name,
                    parameters=sum(p.numel() for p in fast.model.parameters()),
                    hardware=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                    shape=list(xi.shape),
                    iteration=i,
                    baseline=ta,
                    optimized=tb,
                    speed=ta / tb,
                    difference=float(diff),
                    bitwise=np.array_equal(a, b),
                    plans=len(fast.plans.graphs),
                    disabled=len(fast.plans.disabled),
                    memory=torch.cuda.max_memory_reserved() / 2**20,
                    reference_sha=hashlib.sha256(a.tobytes()).hexdigest(),
                )
                print(
                    length,
                    i,
                    round(ta, 3),
                    round(tb, 3),
                    round(ta / tb, 2),
                    diff,
                    row["plans"],
                    row["disabled"],
                    round(row["memory"]),
                )
                with open(sys.argv[1], "a") as f:
                    f.write(json.dumps(row) + "\n")
            assert diff == 0
        del ref, fast
        candidate._load.cache_clear()
        original._load.cache_clear()
        torch.cuda.empty_cache()


compare()
