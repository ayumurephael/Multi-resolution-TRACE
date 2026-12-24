"""Frozen joint MR-TRACE inference. No training labels enter either forward path."""
from collections import defaultdict
from functools import lru_cache
import warnings

import torch
from torch.nn import functional as F

from ..occupancy import as_tensor, bounded, pair, parameters_for_pair
from ..raw_views import bounds, check, TILE, RATES, WINDOW
from .inference import Predictor as _LegacyPredictor


@lru_cache(maxsize=128)
def _plan(length, d):
    """Cache index plans only. Never reuse outputs across records or checkpoints."""
    windows, targets = {}, []
    for k in range((length+TILE-1)//TILE):
        (a,b), (i,j) = bounds(length, d, k)
        key = (d*a, min(length, d*b))
        slot = windows.setdefault(key, len(windows))
        targets.append((slot, i, j))
    groups = defaultdict(list)
    for (left, right), slot in windows.items():
        groups[right-left].append((slot, left, right))
    return tuple(tuple(group) for group in groups.values()), tuple(targets)


def _read(model, values, observed, clock, d, batch_size):
    """One model call per batch of distinct, same-shape windows; gather each target once."""
    B,T,N = values.shape
    groups, targets = _plan(T,d)
    results = {}
    for group in groups:
        # Slice all records at once when possible. Flatten windows x records
        # so a group of short series can share the same high-occupancy launch.
        jobs = [(slot, l, r, i) for slot,l,r in group for i in range(B)]
        chunks = []
        for start in range(0, len(jobs), batch_size):
            sub = jobs[start:start+batch_size]

            def gather(v):
                if len(sub) == 1:
                    _, l, r, i = sub[0]
                    return v[i:i+1,l:r]
                return torch.stack([v[i,l:r] for _,l,r,i in sub])
            x = gather(values)
            active = torch.ones((len(sub),N), device=x.device, dtype=torch.bool)
            out = model(x, gather(observed), gather(clock), active, tasks="tsad", view={"rate":d})
            raw = out["anomaly_raw"]
            chunks.append((raw, out["anomaly_valid"], out["rho"], out["span"].expand_as(raw)))
        columns = [torch.cat(parts, 0).unflatten(0, (len(group), B)) for parts in zip(*chunks)]
        for idx, (slot,_,_) in enumerate(group):
            results[slot] = tuple(col[idx] for col in columns)
    raw, valid, rho, span = (
        torch.cat([results[slot][col][:,i:j] for slot,i,j in targets], -1)
        for col in range(4))
    if raw.shape != (B, (T+d-1)//d):
        raise RuntimeError("Grid did not cover the requested target span")
    check((~valid | raw.isfinite()).all(), "Non-finite valid detector output")
    return raw, valid, rho, span


@torch.inference_mode()
def detect_batch(model, values, observed=None, time=None, *, window_batch=None, complete=False):
    """Full, regularly sampled raw records [B,T,N] -> probabilities, validity [B,T].

    Unobserved measurements need an explicit mask or a nonfinite sentinel. No
    interpolation and no missing-time compression. A completed synthetic parent
    must have full coverage at *every* rate. Tiling is a pure function of T,d.
    """
    if model.training or not getattr(model.config, "occupancy", False):
        raise ValueError("A joint MR-TRACE model in eval mode is required")
    device = next(model.parameters()).device
    x = as_tensor(values, device, torch.float64)
    if x.ndim != 3 or min(x.shape) <= 0:
        raise ValueError("Expected nonempty raw series [B,T,N]")
    B,T,N = x.shape
    obs = torch.isfinite(x) if observed is None else as_tensor(observed, device, torch.bool)
    if obs.shape != x.shape:
        raise ValueError("Observation shape mismatch")
    if complete:
        check(obs.all(), "A complete validation parent cannot contain missing points")
    if time is None:
        clock = torch.arange(T, device=device, dtype=torch.float64).expand(B,-1)
    else:
        clock = as_tensor(time, device, torch.float64)
        if clock.shape == (T,):
            clock = clock.expand(B,-1)
        if clock.shape != (B,T):
            raise ValueError("Expected [T] or [B,T] clock")
        delta = clock.diff()
        check(((delta > 0) & torch.isclose(delta, delta[:,:1], rtol=1e-7, atol=0.)).all(),
              "External rates require a regular physical grid")
    if window_batch is not None and (type(window_batch) is not int or window_batch <= 0):
        raise ValueError("Expected a positive window batch size")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8

    def read(d):
        grid = min(WINDOW, (T+d-1)//d)
        max_batch = max(1, min(32, 131072//(grid*N), 4194304//(grid*N*d)))
        return _read(model,x,obs,clock,d,window_batch or max_batch)

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        raw, valid, _, _ = read(1)
        check((valid == obs.any(-1)).all(), "Native coverage differs from sensor availability")
        fine = bounded(raw.double(), model.config.logit_limit).sigmoid()
        total = torch.zeros_like(fine)
        unavailable = torch.zeros((), device=device, dtype=torch.long)
        for d in RATES[1:]:
            coarse, ok, rho, span = read(d)

            def blocks(x):
                return F.pad(x,(0,-T%d)).unflatten(-1,(-1,d))
            mask = blocks(valid)
            missing = ~ok & mask.any(-1)
            unavailable += missing.sum()
            # A missing coarse cell contributes the unadjusted fine
            # probability. It must not influence the remaining proposals.
            z, *_ = pair(blocks(raw), coarse[...,None], rho[...,None], d, span[...,None],
                         valid=mask & ok[...,None], **parameters_for_pair(model))
            proposal = torch.where(missing[...,None], blocks(fine), z.sigmoid())
            total.add_(proposal.flatten(-2)[:,:T])
    if complete:
        check(unavailable == 0, "A parent proposal has insufficient support")
    elif unavailable.item():
        warnings.warn(f"Fell back to fine probabilities in {int(unavailable)} coarse cells", RuntimeWarning)
    score = (total/(len(RATES)-1)).masked_fill(~valid, 0.)
    check((score.isfinite() & (score >= 0) & (score <= 1)).all(), "Invalid occupancy probabilities")
    return score, valid


def detect(model, values, observed=None, time=None, *, window_batch=None, complete=False):
    """One raw [T,N] record -> score[T], valid[T] tensors on model device."""
    score, valid = detect_batch(model, values[None], None if observed is None else observed[None],
                                time, window_batch=window_batch, complete=complete)
    return score[0], valid[0]


@torch.inference_mode()
def validation_parent(model, records, *, window_batch=None):
    """Same-shape [(values[T,N], y[T], known[T]), ...] -> known scores, labels.

    Caller must pool all ranks and all records before computing average precision.
    """
    if not records:
        raise ValueError("Expected at least one complete validation parent")
    device = next(model.parameters()).device

    def stack(xs, dtype):
        return torch.stack([as_tensor(x,device,dtype) for x in xs])
    values, labels, known = zip(*records)
    score, valid = detect_batch(model, stack(values,torch.float64),
                                window_batch=window_batch, complete=True)
    y, k = stack(labels,torch.float64), stack(known,torch.bool)
    if valid.shape != y.shape or k.shape != valid.shape:
        raise ValueError("Parent label shape mismatch")
    check((~k | (y == 0) | (y == 1)).all(), "Parent known labels must be binary")
    return score[valid & k], y[valid & k].bool()


class Predictor(_LegacyPredictor):
    """Checkpoint adapter with the new grid scorer and event reference semantics."""
    def __init__(self, path, device, *, weights_only=False):
        super().__init__(path,device,weights_only=weights_only)
        if not getattr(self.model.config, "occupancy", False):
            raise ValueError("Expected an occupancy checkpoint")

    def detect(self, values, observed=None, time=None, **options):
        return detect(self.model, values, observed, time, **options)

    def localize(self, values, a, b, **options):
        from .joint_event import localize
        if self.tsad_only:
            raise ValueError("TSAD-only release does not contain a localizer")
        return localize(self.model, values, a, b, **options)

    def outer_scores(self, observations, grid="six"):
        if grid != "six":
            raise ValueError("Occupancy projection requires the six grids")
        score, valid = self.detect(observations)
        return score.cpu().numpy(), valid.long().cpu().numpy()

    def anomaly(self, series, time, first=0, ref=None, width=2048, stride=512):
        if ref is not None or width != WINDOW or stride not in (None, TILE):
            raise ValueError("Use the fixed grid without an external reference")
        score, valid = self.detect(series, time=time)
        return score[first:].cpu().numpy(), valid[first:].cpu().numpy()

    def root(self, series, time, a, b, ref=None, **options):
        score, valid, info = self.localize(series,a,b,time=time,reference=ref,return_info=True,**options)
        self.last_reference_info = info
        return score.cpu().numpy(), valid.cpu().numpy(), len(info["windows"])
