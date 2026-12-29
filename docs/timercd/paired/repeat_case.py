"""Reproduce one paired U audit row with the official Time-RCD weights.

Requires the reference TSB_AD package on PYTHONPATH (see ../../speed/paired/),
a prepared benchmark root (../run_timercd.py) and both pretrained checkpoints.
No ground truth, period or prefix boundary enters either scoring function.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def diagnostic(labels, scores):
    """Single-event diagnostics use labels only after the scores are frozen."""
    ref = np.sort(scores[labels == 0])
    if not len(ref) or not labels.any():
        return {}
    rank = (np.searchsorted(ref, scores, "left") + np.searchsorted(ref, scores, "right")) / (
        2 * len(ref)
    )
    intervals = np.flatnonzero(np.diff(np.r_[0, labels, 0])).reshape(-1, 2)
    singles = intervals[np.diff(intervals, axis=1)[:, 0] == 1, 0]
    if not len(singles):
        return {}
    offsets = singles[:, None] + np.arange(-4, 5)
    nbr = offsets.clip(0, len(labels) - 1)
    valid = (offsets == nbr) & (labels[nbr] == 0)
    gap = scores[singles, None] - scores[nbr]
    local = ((gap > 0) + 0.5 * (gap == 0)) * valid
    ok = valid.any(axis=1)
    return dict(
        single=float((rank[singles] >= 0.99).mean()),
        expanded=float(
            ((rank[nbr] >= 0.99) & (valid | (nbr == singles[:, None]))).any(axis=1).mean()
        ),
        local=float((local.sum(axis=1)[ok] / valid.sum(axis=1)[ok]).mean()) if ok.any() else None,
    )


@torch.inference_mode()
def main(args):
    from TSB_AD.models.Time_RCD import Time_RCD
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.basic_metrics import basic_metricor
    from shifted_attention.evaluation.tsad import backend
    from shifted_attention.evaluation import mr_trace
    from shifted_attention.evaluation._mr_trace_support import RATES, calibrate, support_scores
    from metric_tiles import volume

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    row = pd.read_csv(Path(__file__).with_name("length.csv")).set_index("file").loc[args.file]
    frame = pd.read_csv(args.data / "TSB-AD-U" / args.file).dropna()
    x = frame.iloc[:, :-1].to_numpy()
    y = frame.Label.to_numpy(dtype=int)
    start = int(row.start)
    assert x.shape == (int(row.n), 1) and len(x) - start == int(row.n_eval)
    tp, score_metrics = backend(args.data, paper=True, engine="fast")
    w = int(find_length_rank(x, rank=1))
    wp = int(tp(x, rank=1)) if row.paper else None
    tr = Time_RCD(
        win_size=15000, batch_size=4, input_c=1, device=args.device, checkpoint=str(args.time_rcd)
    )
    mr = mr_trace.load_reader(args.device, str(args.mr_trace), True)

    def vus(lab, s, period):
        if lab.min() == lab.max():
            return None
        return float(volume(basic_metricor(), lab, s, period)[-1])

    def record(lab, s, period):
        assert s.shape == lab.shape and np.isfinite(s).all()
        result = dict(vus=vus(lab, s, period), **diagnostic(lab, s))
        if args.f1 and lab.any() and (lab == 0).any():
            vals = score_metrics(lab, s, period)
            result.update({k: float(vals[k]) for k in ("Affiliation-F", "F1_T", "Standard-F1")})
        return result

    out = dict(file=args.file, w_tsb=w, w_paper=wp)
    if row.tsb:
        raw = x.astype(np.float32)
        if args.frozen_views:
            with np.load(
                args.frozen_views / (Path(args.file).stem + ".npz"), allow_pickle=False
            ) as z:
                logits = [z[f"s{d}"].astype(np.float64) for d in RATES]
            reference = Path(__file__).resolve().parents[2] / "speed/support/manifest.json"
            record_hash = next(
                r
                for r in json.loads(reference.read_bytes())
                if r["task"] == "U" and r["file"] == args.file
            )
            if (
                hashlib.sha256(b"".join(i.tobytes() for i in logits)).hexdigest()
                != record_hash["native_sha"]
            ):
                raise ValueError("Archived view hash differs from the evaluated release")
        else:
            logits = []
            for scale in RATES:
                starts = np.arange(0, len(raw), scale)
                lengths = np.minimum(starts + scale, len(raw)) - starts
                pooled = (
                    np.add.reduceat(raw, starts, axis=0, dtype=np.float64) / lengths[:, None]
                ).astype(np.float32)
                logits.append(mr.view(pooled))
        native = calibrate(logits)
        full = support_scores(raw, native, device=mr.device)
        out["mr_score_sha256"] = hashlib.sha256(full.tobytes()).hexdigest()
        ref = tr.decision_function(x)
        out.update(
            one=record(y, logits[0], w),
            six=record(y, native, w),
            mr_full=record(y, full, w),
            tr_full=record(y, ref, w),
            mr_crop=vus(y[start:], full[start:], w),
            tr_crop=vus(y[start:], ref[start:], w),
        )
    if row.paper and row.suffix_pos:
        for method, s in [
            ("mr", mr.score(x[start:].astype("f"))),
            ("tr", tr.decision_function(x[start:])),
        ]:
            out[method + "_test"] = vus(y[start:], s, w)
            out[method + "_paper"] = record(y[start:], s, wp)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "mr-trace", "time-rcd"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--file", default="001_NAB_id_1_Facility_tr_1007_1st_2014.csv")
    p.add_argument(
        "--frozen-views", type=Path, help="Optional directory of U six-view NPZ archives"
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--f1", action="store_true")
    main(p.parse_args())
