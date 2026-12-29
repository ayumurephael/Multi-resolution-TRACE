"""Evaluate synchronized latency on two TSB-AD development inputs. No evaluation labels are scored."""

import ast
import gc
import hashlib
import inspect
import json
import os
import sys
import random
import time
import traceback
import statistics
from pathlib import Path
import numpy as np
import torch
import pandas as pd
from TSB_AD import model_wrapper as w, HP_list as hp

if not hasattr(np, "Inf"):
    np.Inf = np.inf
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "int"):
    np.int = int
W = Path(os.environ["WEIGHTS"])
D = Path(os.getenv("BENCHMARKS", "benchmarks"))
target = Path(os.getenv("OUT", "bench-results"))
target.mkdir(parents=True, exist_ok=True)
FILES = {
    "U": (
        "003_NAB_id_3_WebService_tr_1362_1st_1462.csv",
        1362,
        "39746eb9f69b47e974f10009ddc12ec9e709a02f73064bf102b381b416159d9c",
    ),
    "M": (
        "040_GHL_id_9_Sensor_tr_50000_1st_92001.csv",
        2048,
        "c2a0f29c6af262fb16251d4663d5e56ef3dc8085f8a278ca2965e37901230699",
    ),
}


def load(t):
    name, n, h = FILES[t]
    f = D / ("TSB-AD-" + t) / name
    assert hashlib.sha256(f.read_bytes()).hexdigest() == h
    x = np.ascontiguousarray(
        pd.read_csv(f).dropna().iloc[:8192, :-1].to_numpy(dtype="d")
    )
    return x[:n].copy(), x


def timing():
    torch.cuda.synchronize()
    return time.perf_counter()


def count(model):
    seen = set()
    params = {}

    def visit(x, d=0):
        if d > 6 or id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, torch.nn.Module):
            params.update({id(p): p for p in x.parameters()})
        elif type(x) in (tuple, list):
            for y in x[:30]:
                visit(y, d + 1)
        elif type(x) is dict:
            for y in x.values():
                visit(y, d + 1)
        elif hasattr(x, "__dict__") and not isinstance(
            x, (type, torch.Tensor, np.ndarray)
        ):
            for y in vars(x).values():
                visit(y, d + 1)

    visit(model)
    return (
        sum(v.numel() for v in params.values()),
        sum(v.numel() for v in params.values() if v.is_cuda),
    )


def init(name, t, tr, x, opts):
    if name.startswith("TiFAD"):
        import huggingface_hub
        from TSB_AD.models import TiFAD

        model_file = W / "tifad/model.pt"
        assert (
            hashlib.sha256(model_file.read_bytes()).hexdigest()
            == "f534f303adc40214d09b5d90711d15697e0dc1fd47b4d0f260acf22f510578b2"
        )
        old = huggingface_hub.hf_hub_download
        try:

            def local(repo, filename, revision):
                assert (repo, filename, revision) == (
                    TiFAD.HF_REPO,
                    TiFAD.HF_FILE,
                    TiFAD.HF_REVISION,
                )
                return str(model_file)

            huggingface_hub.hf_hub_download = local
            TiFAD._load_model(torch.device("cuda"))
            TiFAD._load_model("cuda")
        finally:
            huggingface_hub.hf_hub_download = old
    if name == "VETime":
        opts["checkpoint"] = str(W / ("ve-" + t.lower()))
    if name == "Anlu":
        opts["checkpoint"] = str(W / "anlu/model.safetensors")
    if name.startswith("TSPulse"):
        opts["model"] = str(Path(os.environ["TSP"]) / "weights")
    if name.startswith("Syntropic"):
        from TSB_AD.models.Time_RCD import Time_RCD
        from TSB_AD.models import Syntropic, Syntropic_MP

        ckpt = str(D / "author-weights/pretrain_checkpoint_best_uni.pth")
        s = timing()
        model = Time_RCD(
            win_size=15000, batch_size=64, input_c=1, device="cuda", checkpoint=ckpt
        )
        prep = timing() - s

        def ice(a, *args, **kwargs):
            model.zero_shot(a)
            return np.asarray(model.decision_scores_).ravel()

        Syntropic.time_rcd = ice
        Syntropic_MP.time_rcd = ice
        return lambda a: getattr(w, "run_" + name)(tr, a, **opts), model, prep, True
    if name.startswith("MOMENT"):
        from momentfm import MOMENTPipeline

        if name == "MOMENT_FT" and not hasattr(MOMENTPipeline, "_positional_fix"):
            _forward = MOMENTPipeline.forward

            def _compat_forward(self, x_enc=None, **kwargs):
                return _forward(self, x_enc=x_enc, **kwargs)

            MOMENTPipeline.forward = _compat_forward
            MOMENTPipeline._positional_fix = True
        if not hasattr(MOMENTPipeline, "_base_loader"):
            MOMENTPipeline._base_loader = MOMENTPipeline.from_pretrained
            MOMENTPipeline.from_pretrained = staticmethod(
                lambda model, *a, **kw: MOMENTPipeline._base_loader(
                    str(W / "moment"), *a, **kw
                )
            )
    if name == "OFA":
        from transformers.models.gpt2.modeling_gpt2 import GPT2Model

        if not hasattr(GPT2Model, "_base_loader"):
            GPT2Model._base_loader = GPT2Model.from_pretrained
            GPT2Model.from_pretrained = staticmethod(
                lambda model, *a, **kw: GPT2Model._base_loader(
                    str(W / "gpt2"), *a, **kw
                )
            )
    if name == "TimesFM":
        import timesfm
        import timesfm.timesfm_torch as tm
        from TSB_AD.models.TimesFM import TimesFM

        tm.snapshot_download = lambda *a, **kw: str(W / "timesfm")
        tic = timing()
        model = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="gpu", per_core_batch_size=32, horizon_len=1
            ),
            checkpoint=timesfm.TimesFmCheckpoint(
                huggingface_repo_id="google/timesfm-1.0-200m-pytorch"
            ),
        )
        setup = timing() - tic

        def read(a):
            obj = TimesFM(**opts)
            old = timesfm.TimesFm
            timesfm.TimesFm = lambda *x, **kw: model
            try:
                obj.fit(a)
            finally:
                timesfm.TimesFm = old
            return obj.decision_scores_

        return read, model, setup, False
    if name in {"Lag_Llama", "Chronos", "TimeRCD_MAFT"}:
        if name == "Lag_Llama":
            from gluonts.torch.distributions.studentT import StudentTOutput
            from gluonts.torch.modules.loss import NegativeLogLikelihood

            torch.serialization.add_safe_globals(
                [StudentTOutput, NegativeLogLikelihood]
            )
        if name == "Chronos":
            import autogluon.timeseries.models.chronos.pipeline as chrono
            from autogluon.timeseries import TimeSeriesPredictor

            raw_fit = TimeSeriesPredictor.fit

            def verbose_fit(self, *args, **kwargs):
                kwargs["verbosity"] = 4
                return raw_fit(self, *args, **kwargs)

            TimeSeriesPredictor.fit = verbose_fit
            pipe = chrono.BaseChronosPipeline
            fix = pipe.from_pretrained

            def load_chronos(src, *args, **kwargs):
                assert src in ("autogluon/chronos-t5-base", "amazon/chronos-t5-base")
                return fix(str(W / "chronos"), *args, **kwargs)

            pipe.from_pretrained = staticmethod(load_chronos)
        if name == "TimeRCD_MAFT":
            opts["device"] = "cuda"
            opts["timercd_checkpoint"] = str(
                D / "author-weights/pretrain_checkpoint_best_uni.pth"
            )
            opts["adapter_checkpoint_dir"] = "adapter"
            return lambda a: w.run_TimeRCD_MAFT(tr, a, **opts), None, 0.0, True
        return lambda a: getattr(w, "run_" + name)(a, **opts), None, 0.0, False
    fn = getattr(w, "run_" + name)
    pre = name in w.Semisupervise_AD_Pool
    inp = (tr, x) if pre else (x,)
    # Execute the official wrapper up to its score stage exactly once, exposing the fitted detector.
    code = ast.parse(inspect.getsource(fn))
    body = code.body[0].body
    cut = None
    for i, stmt in enumerate(body):
        if any(
            isinstance(n, ast.Attribute)
            and n.attr in ("decision_function", "decision_scores_", "zero_shot")
            for n in ast.walk(stmt)
        ):
            cut = i
            break
    assert cut is not None
    body[cut:] = [ast.Return(ast.Call(ast.Name("locals", ast.Load()), [], []))]
    ns = w.__dict__.copy()
    exec(compile(ast.fix_missing_locations(code), "<wrapper setup>", "exec"), ns)
    start = timing()
    conf = ns[fn.__name__](*inp, **opts)
    setup = timing() - start
    obj = conf.get("detector", conf.get("clf"))
    if name == "Anlu":
        obj._bench_model = obj._model()
    if name.startswith("TiFAD"):
        obj._bench_model = TiFAD._load_model(obj.device)

    def score(a):
        if name == "StreamVAE":
            a = (a - conf["mu"]) / conf["sd"]
        if name == "VETime":
            return obj.zero_shot(a)
        if name == "MOMENT_ZS":
            obj.zero_shot(a)
            return obj.decision_scores_
        return obj.decision_function(a)

    return score, obj, setup, pre


def measure(name, t):
    tr, x = load(t)
    opts = dict(
        (
            hp.Optimal_Uni_algo_HP_dict if t == "U" else hp.Optimal_Multi_algo_HP_dict
        ).get(name, {})
    )
    random.seed(2024)
    torch.manual_seed(2024)
    np.random.seed(2024)
    if torch.cuda.mem_get_info()[0] < 24 * 2**30:
        raise RuntimeError("shared node has less than 24 GiB remaining")
    fn, obj, setup, pre = init(name, t, tr, x, opts)
    rows = []
    for k in (2048, 8192):
        a = x[:k].copy()
        times = []
        hashes = []
        torch.cuda.reset_peak_memory_stats()
        modules = {}
        if obj is None:

            def inspect_params(module, args):
                typ = type(module).__module__ + "." + type(module).__qualname__
                if typ in modules:
                    return
                modules[typ] = count(module)

            hook = torch.nn.modules.module.register_module_forward_pre_hook(
                inspect_params
            )
        for i in range(4):
            start = timing()
            y = fn(a)
            if i == 0 and obj is None:
                hook.remove()
                print(
                    "Observed",
                    name,
                    t,
                    sorted(modules.items(), key=lambda pair: -pair[1][0])[:12],
                )
            if torch.is_tensor(y):
                y = y.detach().cpu().numpy()
            y = np.asarray(y).reshape(-1)
            seconds = timing() - start
            if len(y) != k or not np.isfinite(y).all():
                raise ValueError(
                    f"got {len(y)} scores for {k} rows, finite={np.isfinite(y).all()}"
                )
            times.append(seconds)
            hashes.append(hashlib.sha256(y.tobytes()).hexdigest())
            if (
                i == 1
                and seconds >= 4
                and (
                    name in ("Chronos", "TimeRCD_MAFT", "MOMENT_FT", "OFA", "Lag_Llama")
                    or (name.startswith("TSPulse") and t == "M")
                )
            ):
                break
        params, cuda = (
            count(obj) if obj is not None else max(modules.values(), default=(0, 0))
        )
        if name == "TimeRCD_MAFT":
            from countmaft import adapter_count

            params += adapter_count()
        rows.append(
            dict(
                task=t,
                source=FILES[t][0],
                method=name,
                physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                hardware=torch.cuda.get_device_name(0),
                torch=str(torch.__version__),
                n=k,
                c=x.shape[1],
                train=len(tr) if pre else 0,
                setup_s=setup,
                parameters=params,
                cuda_parameters=cuda,
                seconds=statistics.median(times[1:]),
                times=times,
                hashes=hashes,
                module_summary=modules,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
        )
        (target / f"{name}_{t}_{k}.json").write_text(json.dumps(rows[-1], indent=2))
        print(
            "DONE", name, t, k, params, cuda, round(rows[-1]["seconds"], 5), flush=True
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(
        float(os.getenv("LIMIT", "4"))
        * (1 << 30)
        / torch.cuda.get_device_properties(0).total_memory
    )
    failures = 0
    for item in sys.argv[1:]:
        name, split = (item + ":UM").split(":")[:2]
        for t in split:
            if (target / f"{name}_{t}_8192.json").exists():
                continue
            print("START", name, t, flush=True)
            try:
                measure(name, t)
            except (Exception, SystemExit):
                failures += 1
                traceback.print_exc()
                (target / f"{name}_{t}.err").write_text(traceback.format_exc())
            gc.collect()
            torch.cuda.empty_cache()

    if failures:
        raise SystemExit(f"{failures} method/split pairs failed")
