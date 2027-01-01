"""Opt-in GW-SRSA diagnostics for isolated eval windows and retrospective files.

inspect_window consumes a single raw window [1,T,N]. Use the
same precision context as production. Gate removals use (stage, target,
stream, source), e.g. (2, 1, 'time', 32), and renormalize the remaining
logits. These are interventions on mixture weights, not retrained networks.
Only event_coverage and point_gradient_norms consume labels. Neither function
changes inference, model state or checkpoint selection.
"""
import numpy as np
import torch
from torch.nn import functional as F

from .. import multiresolution as mr
from ..config import GainMultiResolutionConfig
from .softplus import SixScaleSoftplus


def _check(model):
    if model.training or not isinstance(model.config, GainMultiResolutionConfig):
        raise ValueError("Expected a GW-SRSA model in eval mode")


@torch.no_grad()
def inspect_window(model, values, observed, time, channels, rows=None, *, window_id,
                   external_grid=1, detail=False, remove_edge=None, candidates=None):
    """Return gate denominators, raw point logits and last-round RCA support.

    Pass an optional [1,N] event candidate mask. Set detail=True to return
    detached CPU tensors as well. No hooks persist beyond this call.
    """
    _check(model)
    if len(values) != 1:
        raise ValueError("Pass one window with its own window_id")
    report = {"window_id": window_id, "view": "clean", "external_grid": external_grid,
              "atf": [], "removed": remove_edge}
    handles, captured = [], {}

    def gate_hook(stage, stream):
        def inspect(gate, args, output):
            features, available, logits = output
            prefix = stage, gate.target, stream
            if remove_edge and remove_edge[:3] == prefix:
                available = available.clone()
                available[..., gate.scales.index(remove_edge[3])] = False
            dtype = torch.float64 if args[0][0].dtype == torch.float64 else torch.float32
            weights = mr.safe_weights(logits.to(dtype), available, -1)
            full = available.all(-1)
            n = int(full.sum())
            for i, scale in enumerate(gate.scales):
                entry = dict(stage=stage, target=gate.target, stream=stream, source=scale,
                             target_valid=int(available.any(-1).sum()), available=int(available[..., i].sum()),
                             gate_sum=float(weights[..., i].double().sum()), all_available=n,
                             conditional_mean=float(weights[..., i][full].double().mean()) if n else None)
                if detail:
                    entry.update(weights=weights[..., i].cpu(), valid=available[..., i].cpu())
                report["atf"].append(entry)
            return features, available, logits
        return inspect

    def save_fine(module, args, output):
        captured.update(h=output[1], valid=args[1][1])

    gates = {(stage, int(key), stream): gate
             for stage, layer in enumerate(model.atf.layers, 1)
             for key, pair in layer.items()
             for stream, gate in zip(("time", "channel"), pair)}
    if remove_edge is not None:
        gate = gates.get(remove_edge[:3])
        if (gate is None or len(remove_edge) != 4 or remove_edge[3] not in gate.scales
                or gate.target == remove_edge[3]):
            raise ValueError("Choose one active cross-scale ATF edge")
    try:
        handles.append(model.atf.register_forward_hook(save_fine))
        for (stage, _, stream), gate in gates.items():
            handles.append(gate.register_forward_hook(gate_hook(stage, stream)))
        out = model(values, observed, time, channels, rows, tasks="tsad")
    finally:
        for handle in handles:
            handle.remove()
    z, ok = out["anomaly_logits"], out["anomaly_valid"]
    report.update(valid_points=int(ok.sum()), fine_logit_sum=float(z[ok].double().sum()))
    if detail:
        report.update(fine_logits=z.cpu(), point_valid=ok.cpu())
    if not hasattr(model, "acer_q"):
        if candidates is not None:
            raise ValueError("A TSAD-only export has no event candidates")
        return report

    h, valid = captured["h"], captured["valid"]
    seen = mr.prepare(values, observed, time, channels, rows)[1]
    padded = F.pad(seen, (0, (-values.shape[1]) % model.config.patch_width))
    _, evidence = model.point_evidence(h, padded, need_tsad=False)
    result = model.root_from_evidence(h, evidence, valid, return_readout=True)
    root, live = result["root_logits"], result["root_valid"]
    blocks = result["root_rounds"][:, -1]
    if candidates is None:
        candidates = channels.bool()
    if candidates.shape != live.shape or candidates.dtype != torch.bool:
        raise ValueError("Expected bool candidates [1,N]")
    report.update(valid_blocks=int(valid.sum()), block_logit_sum=float(blocks[valid].double().sum()),
                  valid_channels=int(live.sum()), candidates=int(candidates.sum()),
                  covered_candidates=int((live & candidates).sum()))
    if detail:
        report.update(root_logits=root.cpu(), root_valid=live.cpu(), block_logits=blocks.cpu(),
                      root_scores=result["root_scores"].cpu(), root_rounds=result["root_rounds"].cpu(),
                      root_round_scores=result["root_round_scores"].cpu(),
                      block_valid=valid.cpu(), candidate_mask=candidates.detach().cpu())
    return report


@torch.enable_grad()
def point_gradient_norms(model, values, observed, time, channels, rows=None, *, labels, known):
    """Norm of mean valid point BCE gradient at each pre-ATF feature tensor.

    Capture independent feature leaves on a fixed eval microbatch. This avoids
    differentiating through the shared encoder or writing parameter gradients.
    """
    _check(model)
    leaves = {}

    def save_inputs(module, args):
        leaves.update({d: h.detach().requires_grad_() for d, h in args[0].items()})
        return (leaves, *args[1:])

    handle = model.atf.register_forward_pre_hook(save_inputs)
    try:
        out = model(values, observed, time, channels, rows, tasks="tsad")
    finally:
        handle.remove()
    z = out["anomaly_logits"]
    if labels.shape != z.shape or known.shape != z.shape or known.dtype != torch.bool:
        raise ValueError("Expected point labels and bool known [B,T]")
    ok = out["anomaly_valid"] & known
    y = labels[ok].to(z.dtype)
    if not len(y) or not ((y == 0) | (y == 1)).all():
        raise ValueError("Need at least one known point and binary labels")
    bce = F.binary_cross_entropy_with_logits(z[ok], y)
    grad = torch.autograd.grad(bce, tuple(leaves.values()))
    return {"points": len(y), "norms": {d: float(g.double().norm()) for d, g in zip(leaves, grad)}}


def inspect_file(model, observations, *, grid="six", detail=False):
    """Use the exact benchmark scorer and record each grid before fusion."""
    _check(model)
    grids = {}

    def observe(r, centers, logits, counts, aligned, positive):
        valid = counts > 0
        item = dict(covered=int(valid.sum()), bins=len(valid), window_hits=int(counts.sum()),
                    logit_sum=float(logits[valid].sum()), aligned_sum=float(aligned.sum()),
                    softplus_sum=float(positive.sum()))
        if detail:
            item.update(centers=centers, logits=logits, counts=counts, aligned=aligned, scores=positive)
        grids[r] = item

    scores, counts = SixScaleSoftplus(model, grid=grid).score_with_coverage(observations, on_grid=observe)
    result = dict(grids=grids, scored=int((counts > 0).sum()), score_sum=float(scores.sum()))
    if detail:
        result.update(scores=scores, counts=counts)
    return result


def event_coverage(scores, labels, *, detail=False):
    """Post-hoc only. Pass one complete file, keeping its original time axis."""
    z, y = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    if (z.ndim != 1 or y.shape != z.shape or not len(z) or not np.isfinite(z).all()
            or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected finite scores and binary labels on one nonempty time axis")
    normal = y == 0
    n = int(normal.sum())
    if not n:
        return {"normal": 0, "threshold": None, "fpr": None, "groups": {}}
    threshold = float(np.quantile(z[normal], .95, method="linear"))
    hit = z > threshold
    fp = int(hit[normal].sum())
    report = dict(normal=n, false_positives=fp, threshold=threshold, fpr=fp/n, groups={})
    if detail:
        report["events"] = []
    edges = np.flatnonzero(np.diff(np.pad(y.astype(np.int8), 1)))
    for start, end in edges.reshape(-1, 2).tolist():
        length = end - start
        bucket = "1-8" if length <= 8 else "9-256" if length <= 256 else ">256"
        q = length // 4
        cuts = dict(full=(start, end), start=(start, start+q), middle=(start+q, end-q), tail=(end-q, end))
        row = {}
        for part, (a, b) in cuts.items():
            count = int(hit[a:b].sum())
            coverage = count/(b-a) if b > a else None
            row[part] = coverage
            for key in (bucket, "all"):
                group = report["groups"].setdefault(key, {})
                stats = group.setdefault(part, dict(events=0, detected=0, points=0, hits=0, coverage_sum=0.))
                if b > a:
                    stats["events"] += 1
                    stats["detected"] += int(count > 0)
                    stats["points"] += b-a
                    stats["hits"] += count
                    stats["coverage_sum"] += coverage
        if detail:
            report["events"].append(dict(begin=start, end_exclusive=end, coverage=row))
    for group in report["groups"].values():
        for stats in group.values():
            stats["event_mean"] = stats["coverage_sum"]/stats["events"] if stats["events"] else None
            stats["point_mean"] = stats["hits"]/stats["points"] if stats["points"] else None
    return report
