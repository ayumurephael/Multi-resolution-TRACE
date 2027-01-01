"""Label-free TSB-AD inference followed by a separate official scoring process."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from .assets import TSB_REV, digest, save_json
from ..config import GainMultiResolutionConfig
from .softplus import GRIDS, WINDOW_SIZE, STEP_SIZE
from .inference import starts
from .tsad import TSB_METRICS, inventory, backend, summarize


def _code_hash():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _id_hash(idx):
    return hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()


def _inputs(path):
    # No filename metadata, label or reference interval is ever passed to the model.
    observations = pd.read_csv(path, usecols=lambda c: c != "Label").dropna()
    x = observations.to_numpy(dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Invalid observations in {path}")
    return x, observations.index.to_numpy(dtype=np.int64)


def _save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _verify(scores, counts, rows):
    if (scores.dtype != np.float64 or scores.shape != rows.shape or counts.shape != rows.shape
            or not np.issubdtype(counts.dtype, np.integer) or np.any(counts <= 0)
            or not np.isfinite(scores).all() or len(rows) == 0):
        raise ValueError("Expected finite FP64 scores and positive native counts at every retained row")


def _predict_one(predictor, identity, path, split, output, checkpoint):
    x, rows = _inputs(path)
    if identity["predictor"] != GainMultiResolutionConfig.expected_architecture:
        x = x.astype(np.float32)  # Legacy checkpoints were evaluated at CSV FP32.
    descriptor = dict(identity, split=split, file=path.name, source_sha256=digest(path),
                      retained_sha256=_id_hash(rows))
    result = output/split/(path.stem + ".npz")
    meta = output/split/(path.stem + ".prediction.json")
    if meta.is_file() and result.is_file():
        cached = json.loads(meta.read_text(encoding="utf8"))
        if cached.get("identity") == descriptor and cached.get("scores_sha256") == digest(result):
            return cached
    device = torch.device(identity["device"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    if predictor is None:
        from .mr_trace import score
        scores = score(x, device=str(device), checkpoint=checkpoint)
        # Input rows are all finite. Count real windows only, including the
        # right-aligned final window but not any duplicate GPU padding.
        delta = np.zeros(len(x) + 1, dtype=np.int32)
        for first in starts(len(x), WINDOW_SIZE, STEP_SIZE):
            delta[first] += 1
            delta[min(first + WINDOW_SIZE, len(x))] -= 1
        counts = delta[:-1].cumsum(dtype=np.int32)
    else:
        scores, counts = predictor.outer_scores(x, identity["grid"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    _verify(scores, counts, rows)
    _save_arrays(result, score=scores, valid_windows=counts, source_rows=rows)
    row = dict(identity=descriptor, scores_sha256=digest(result), n=len(rows), channels=x.shape[1],
               seconds=seconds, peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                      if device.type == "cuda" else None))
    save_json(meta, row)
    return row


def run_grid(args, predictor, grid):
    if args.width not in (None, WINDOW_SIZE) or args.stride not in (None, STEP_SIZE):
        raise ValueError("The TSB-AD external-grid protocol fixes width=2048, stride=512")
    splits = ["U", "M"] if args.split == "both" else [args.split or "M"]
    jobs = [(s, p) for s in splits for p in inventory(args.data, s, False)]
    checkpoint_sha = digest(args.checkpoint)
    if predictor is None:
        from ._mr_trace_weights import release_config
        config = release_config(args.checkpoint)
        if config is None:
            raise ValueError("Expected a production TRACE export")
        device = torch.device(args.device)
        bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        precision = "bf16-matmul-fp32-state" if bf16 else "fp32"
    else:
        config = predictor.model.config
        device = predictor.device
        precision = predictor.precision
    identity = dict(predictor=config.architecture_id, checkpoint_sha256=checkpoint_sha,
                    model_config=asdict(config), tsad_only=predictor is None or predictor.tsad_only,
                    precision=precision, device=str(device),
                    hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
                    metric_commit=TSB_REV, metric_engine="official", code_sha256=_code_hash(),
                    protocol="tsb", protocol_version="tsb-ad-m-mean-softplus-mr-logit-v1",
                    grid=grid, outer_scales=list(GRIDS[grid]), internal_scales=[1, 8, 32] if predictor is None or predictor.is_mr else [1],
                    width=WINDOW_SIZE, stride=STEP_SIZE, normalization="window-median-iqr-linear-clip30",
                    aggregation="mean-overlap-logits/center-interpolation/softplus/mean-grids",
                    input="all-retained-feature-rows-no-prefix", period="csv-precision-first-channel-rank1")
    if isinstance(config, GainMultiResolutionConfig):
        if grid != "six":
            raise ValueError("MR-TRACE(ZS) requires six external grids")
        identity.update(protocol_version="trace-rca2-v3", model_name="TRACE",
                        normalization=config.input_normalization,
                        inference_path="released-tsad" if predictor is None else "project-model",
                        aggregation="calibrated-six-grid/guard8_768_lin")
    # Use canonical JSON types in memory too, including configs with tuples.
    identity = json.loads(json.dumps(identity, allow_nan=False))
    out = args.output
    manifest = dict(identity=identity, splits=splits, complete=False)
    save_json(out/"prediction-manifest.json", manifest)
    receipts = []
    for i, (split, path) in enumerate(jobs, 1):
        receipt = _predict_one(predictor, identity, path, split, out, args.checkpoint)
        receipts.append(receipt)
        print(f"[{i}/{len(jobs)}] {split}/{path.name} n={receipt['n']} "
              f"seconds={receipt['seconds']:.3f}", flush=True)
    manifest.update(complete=True, files=receipts)
    save_json(out/"prediction-manifest.json", manifest)
    if not getattr(args, "predict_only", False):
        # Metrics run with no access to a model object, checkpoint or inference callback.
        subprocess.run([sys.executable, "-m", "shifted_attention.evaluation", "score-tsb",
                        "--data", str(args.data), "--output", str(out)], check=True)


def _metrics(raw):
    result = {key: float(raw[key]) for key in TSB_METRICS}
    if not all(np.isfinite(v) and -1.e-12 <= v <= 1. + 1.e-12 for v in result.values()):
        raise ValueError("Official evaluation requires nine finite metrics in [0,1]")
    return result


def _score_one(path, split, out, receipt, identity, period, compute):
    result = out/split/(path.stem + ".npz")
    jpath = out/split/(path.stem + ".json")
    frame = pd.read_csv(path)
    features = frame.drop(columns="Label")
    keep = features.notna().all(axis=1)
    rows = frame.index[keep].to_numpy(dtype=np.int64)
    descriptor = dict(identity, split=split, file=path.name, source_sha256=digest(path),
                      retained_sha256=_id_hash(rows))
    if receipt["identity"] != descriptor or receipt["scores_sha256"] != digest(result):
        raise ValueError(f"Prediction identity mismatch for {path.name}. Re-run inference.")
    y = frame.loc[keep, "Label"]
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(f"Expected two binary classes in retained rows of {path.name}")
    y = y.to_numpy(dtype=int)
    first = features.loc[keep].iloc[:, :1].to_numpy(dtype=np.float64)
    with np.load(result, allow_pickle=False) as arrays:
        scores = arrays["score"]
        _verify(scores, arrays["valid_windows"], rows)
        if not np.array_equal(rows, arrays["source_rows"]):
            raise ValueError(f"Retained row order differs from label order for {path.name}")
    if jpath.is_file():
        cached = json.loads(jpath.read_text(encoding="utf8"))
        if cached.get("identity") == descriptor and cached.get("scores_sha256") == receipt["scores_sha256"]:
            _metrics(cached["metrics"])
            return cached
    sw = int(period(first, rank=1))
    metrics = _metrics(compute(y, scores, sw))
    source = path.name.partition("_id_")[0].partition("_")[2]
    row = dict(receipt, split=split, file=path.name, dataset=source, start_row_retained=0,
               original_rows=len(frame), retained_rows=len(rows), positive_rows=int(y.sum()),
               without_evidence=0, period=sw, normalization=identity["normalization"],
               metrics=metrics, metric_status="scored")
    save_json(jpath, row)
    return row


def evaluate(base, out):
    """Read labels and invoke locked official metrics only after all predictions are present."""
    manifest_file = out/"prediction-manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf8"))
    identity = manifest["identity"]
    if (not manifest.get("complete") or identity["code_sha256"] != _code_hash()
            or identity["metric_commit"] != TSB_REV):
        raise ValueError("Incomplete or incompatible predictions. Re-run inference.")
    splits = manifest["splits"]
    if splits not in (["U"], ["M"], ["U", "M"]):
        raise ValueError("Unexpected evaluation split")
    jobs = [(s, p) for s in splits for p in inventory(base, s, False)]
    if len(jobs) != len(manifest["files"]):
        raise ValueError("Incomplete TSB-AD Eva file list")
    period, compute = backend(base, False, "official")
    rows = []
    for i, ((split, path), receipt) in enumerate(zip(jobs, manifest["files"]), 1):
        row = _score_one(path, split, out, receipt, identity, period, compute)
        rows.append(row)
        print(f"[{i}/{len(jobs)}] {split}/{path.name} VUS-PR={row['metrics']['VUS-PR']}", flush=True)
    summary = summarize(rows)
    percentages = {s: {k: 100*v for k, v in summary["split_series_weighted"][s]["metrics"].items()}
                   for s in splits}
    save_json(out/"summary.json", dict(summary, identity=identity, splits=splits,
              manifest_sha256=digest(manifest_file), file_macro_percent=percentages,
              metric_status_counts={"scored": len(rows)}))
    print(json.dumps(percentages, indent=2), flush=True)
