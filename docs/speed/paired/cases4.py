import torch, numpy as np, json
from TSB_AD.models import MR_TRACE as ref
from shifted_attention.evaluation import mr_trace as cand

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.cuda.set_per_process_memory_fraction(
    10 * 2**30 / torch.cuda.get_device_properties(0).total_memory
)
rng = np.random.default_rng(123)


@torch.inference_mode()
def main():
    for u, ns in [(True, [1]), (False, [2, 3, 7, 19, 32, 51, 128])]:
        a = ref.load_reader("cuda", None, u)
        b = cand.load_reader("cuda", None, u)
        for n in ns:
            for t in [9, 64, 257, 512, 797, 1023, 1024, 1361, 1536, 2041, 2048]:
                for k in (1, min(12, 88 // n)) if t in [1024, 2048] and n <= 32 else (1,):
                    x = rng.standard_normal((k, t, n), dtype=np.float32)
                    x[:, :, ::3] *= 0.01
                    if n > 1:
                        x[:, :, 1] = 0
                    p = a._predict(x, False)
                    q = b._call(torch.from_numpy(x).cuda()).float().cpu().numpy()
                    d = float(np.max(np.abs(p - q)))
                    print(k, t, n, d, flush=True)
                    with open("cases4.jsonl", "a") as f:
                        f.write(
                            json.dumps(
                                dict(b=k, t=t, c=n, error=d, exact=bool(np.array_equal(p, q)))
                            )
                            + "\n"
                        )
        del a, b
        ref._load.cache_clear()
        cand._load.cache_clear()
        torch.cuda.empty_cache()


main()
