"""Run the frozen MR-TRACE(ZS) 19k reader on the TimeRCD Table 1 suffixes.

Install the model repo with pip install ".[benchmarks]". DATA must contain the
full TSB-AD-U and TSB-AD-M CSV folders plus source-verified/TimeRCD. Prepare them
with shifted_attention.evaluation.assets.prepare(Path(DATA), ["tsad"]) if needed.

python run_timercd.py --data DATA --checkpoint MR-TRACE-19k.pt --output OUT --device cuda
Add --smoke-test to score three files in a separate OUT/smoke-test folder.
Rerun the same command to resume. The per-file, per-source and split CSVs and
summary.json report fractions. Counts retain the six all-negative suffixes,
whose scores are saved but whose metrics are undefined.
"""
import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


METRICS = ("Affiliation-F", "F1_T", "Standard-F1", "VUS-PR")
# Sorted lines "split/filename sha256\n" for all 768 files of the evaluated release.
MANIFEST = "87ad841283b8330f4d675381fbce3627c42f663039265b4bf1aff8b81a97f174"
SMOKE = {
    "010_NAB_id_10_WebService_tr_500_1st_271.csv",
    "277_NEK_id_1_WebService_tr_500_1st_17.csv",
    "016_MSL_id_15_Sensor_tr_500_1st_780.csv",
}


def manifest(base):
    from shifted_attention.evaluation.assets import digest
    from shifted_attention.evaluation.tsad import file_info, inventory

    rows = []
    for split in ("U", "M"):
        for path in inventory(base, split, paper=True):
            dataset, start = file_info(path.name)
            rows.append(dict(split=split, dataset=dataset, file=path.name, start=start,
                             sha256=digest(path)))
    lines = sorted(f"{r['split']}/{r['file']} {r['sha256']}\n" for r in rows)
    if hashlib.sha256("".join(lines).encode()).hexdigest() != MANIFEST:
        raise ValueError("The file list or CSV contents differ from the 768-file release.")
    return rows


def evaluate(row, args, identity, period, compute):
    import numpy as np
    import pandas as pd
    from shifted_attention.evaluation.assets import digest, save_json
    from shifted_attention.evaluation.mr_trace import score

    stem = Path(row["file"]).stem
    record = args.output / "records" / (stem + ".json")
    saved = args.output / "scores" / (stem + ".npy")
    if record.is_file() and saved.is_file():
        cached = json.loads(record.read_text(encoding="utf8"))
        if (cached.get("identity") == identity and cached["sha256"] == row["sha256"]
                and cached["score_sha256"] == digest(saved)):
            return cached
    path = args.data / ("TSB-AD-" + row["split"]) / row["file"]
    original = pd.read_csv(path)
    frame = original.dropna()
    full = frame.drop(columns=["Label"]).to_numpy(dtype=np.float32)
    start = row["start"]
    if not (0 < start < len(frame) and np.isfinite(full).all()):
        raise ValueError(f"Invalid observations or split in {path}")
    # Slice before inference. Neither prefix nor labels nor period enter the detector.
    scores = score(full[start:], device=args.device, checkpoint=str(args.checkpoint))
    if scores.shape != (len(full) - start,) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid score vector for {path}")
    with tempfile.NamedTemporaryFile(dir=saved.parent, delete=False) as f:
        np.save(f, scores, allow_pickle=False)
    os.replace(f.name, saved)

    # TimeRCD's period finder receives the full retained TWO-dimensional matrix.
    width = int(period(full, rank=1))
    labels = frame["Label"].to_numpy()[start:]
    if not np.isin(labels, (0, 1)).all() or labels.all():
        raise ValueError(f"Unexpected labels for {path}")
    labels = labels.astype(np.int64)
    if labels.any():
        values = compute(labels, scores, width)
        metrics = {key: float(values[key]) for key in METRICS}
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError(f"Nonfinite metric for {path}")
    else:
        metrics = dict.fromkeys(METRICS)
    result = dict(**row, identity=identity, original_rows=len(original), retained_rows=len(full),
                  channels=full.shape[1], n=len(scores), positive_points=int(labels.sum()),
                  period=width, score_sha256=digest(saved), metrics=metrics,
                  metric_status="scored" if labels.any() else "all-negative")
    save_json(record, result)
    return result


def export(rows, output, identity):
    import pandas as pd
    from shifted_attention.evaluation.assets import save_json
    from shifted_attention.evaluation.tsad import summarize

    excluded = Counter(r["dataset"] for r in rows if r["metric_status"] == "all-negative")
    counts = Counter(r["split"] for r in rows)
    if not identity["smoke_test"]:
        if counts != {"U": 700, "M": 68} or excluded != {"NEK": 1, "YAHOO": 5}:
            raise ValueError(f"Unexpected sample counts {counts}, exclusions {excluded}")
    summary = summarize(rows)
    per_file = [{**{k: v for k, v in row.items() if k not in ("identity", "metrics")},
                 **row["metrics"]} for row in rows]
    sources = []
    for name, values in summary["dataset"].items():
        split, dataset = name.split("-", 1)
        sources.append(dict(split=split, dataset=dataset, registered=values["files"],
                            valid=values["finite_denominator"]["VUS-PR"], **values["metrics"]))
    groups = []
    for split in ("U", "M"):
        by_source = summary["split_dataset_equal"][split]
        by_file = summary["split_series_weighted"][split]
        for mode, values in (("dataset_equal", by_source), ("file_equal", by_file)):
            groups.append(dict(split=split, averaging=mode, registered=counts[split],
                               valid=by_file["finite_denominator"]["VUS-PR"],
                               sources=by_source["finite_denominator"]["VUS-PR"], **values["metrics"]))
    for name, values in (("per_file", per_file), ("per_source", sources), ("by_split", groups)):
        pd.DataFrame(values).to_csv(output / (name + ".csv"), index=False, encoding="utf-8-sig")
    save_json(output / "summary.json", dict(identity=identity, counts=dict(counts),
              all_negative=dict(excluded), score_unit="fraction", **summary))
    print(pd.DataFrame(groups).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("data", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    import torch
    from shifted_attention.evaluation import mr_trace
    from shifted_attention.evaluation._mr_trace_weights import SHA256
    from shifted_attention.evaluation.assets import TIMERCD_REV, digest
    from shifted_attention.evaluation.tsad import backend

    if digest(args.checkpoint) != SHA256:
        raise ValueError("Expected the published MR-TRACE-19k.pt checkpoint.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("Use cpu, cuda or cuda:N")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.manual_seed(17)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    jobs = manifest(args.data)
    if args.smoke_test:
        args.output /= "smoke-test"
        jobs = [r for r in jobs if r["file"] in SMOKE]
    (args.output / "scores").mkdir(parents=True, exist_ok=True)
    period, compute = backend(args.data, paper=True, engine="fast")
    modules = ("mr_trace.py", "_mr_trace.py", "_mr_trace_support.py", "tsad.py")
    identity = dict(model="MR-TRACE(ZS)", checkpoint_sha256=SHA256, metric_revision=TIMERCD_REV,
                    manifest_sha256=MANIFEST, device=args.device, torch=str(torch.__version__),
                    code={n: digest(Path(mr_trace.__file__).with_name(n)) for n in modules},
                    runner=digest(__file__), protocol="TimeRCD Table 1 suffix, fast",
                    smoke_test=args.smoke_test)
    rows = []
    for i, row in enumerate(jobs, 1):
        result = evaluate(row, args, identity, period, compute)
        rows.append(result)
        print(f"[{i}/{len(jobs)}] {row['file']} VUS-PR={result['metrics']['VUS-PR']}", flush=True)
    export(rows, args.output, identity)


if __name__ == "__main__":
    main()
