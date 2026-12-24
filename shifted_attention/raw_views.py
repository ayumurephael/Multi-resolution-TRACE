"""Physical-grid transforms for MR-TRACE occupancy training and evaluation.

Public model inputs use [B,T,N]. Helpers below consume prepare()'s channels-first
[B,N,T] buffers. Never pass labels or a clean token cache into these functions.
"""
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

RATES = (1, 2, 4, 8, 16, 32)
STRIDES = (1, 8, 32)
PATCH = 8
TILE = 512
WINDOW = 2048


def bounds(length: int, rate: int, tile: int):
    """Global grid interval and its *local* target interval (both half open)."""
    if length < 1 or rate not in RATES or not 0 <= tile < (length+TILE-1)//TILE:
        raise ValueError("Invalid length, external rate or target tile")
    size = (length+rate-1)//rate
    start = min(max(0, TILE*(tile//rate)-768), max(0, size-WINDOW))
    target = tile*TILE//rate
    return (start, min(size, start+WINDOW)), (target-start, min(size, target+TILE//rate)-start)


def _groups(x, n):
    return F.pad(x, (0, -x.size(-1) % n)).unflatten(-1, (-1, n))


def check(flag, message):
    """Asynchronous tensor assertion for hot CUDA paths."""
    if flag.is_cuda:
        torch._assert_async(flag, message)
    elif not bool(flag):
        raise ValueError(message)


def _first(x, seen):
    # argmax returns index 0 for all-missing channels, whose value is zero.
    return x.gather(-1, seen.to(torch.uint8).argmax(-1, keepdim=True))


def _work(x, seen):
    # Center at a visible reading before any pooling. In particular, the peak
    # used on the reconstruction branch is computed before targets are read.
    x = torch.where(seen, x.double(), 0.)
    origin = _first(x, seen)
    residual = torch.where(seen, x-origin, 0.)
    peak = residual.abs().amax(-1, keepdim=True)
    check(peak.isfinite().all(), "Nonfinite measurement or overflowing subtraction")
    return residual / torch.where(peak > 0, peak, 1.), origin, peak


def _rms(residual, seen):
    # Scaling by the max preserves an RMS for extremely small relative changes.
    diff = torch.where(seen, residual, 0.)
    peak = diff.abs().amax(-1, keepdim=True)
    norm = diff/torch.where(peak > 0, peak, 1.)
    mean = norm.square().sum(-1, keepdim=True) / seen.sum(-1, keepdim=True).clamp_min(1)
    return peak * torch.where(peak > 0, mean, 1.).sqrt()


def _stats(y, seen):
    indices = (seen.sum(-1)-1).clamp_min(0)
    idx = torch.stack((indices, indices*2, indices*3), -1)
    ordered = y.masked_fill(~seen, torch.inf).sort(-1).values
    low = ordered.gather(-1, idx//4)
    high = ordered.gather(-1, (idx+3)//4)
    present = seen.any(-1, keepdim=True)
    low = low.masked_fill(~present, 0.)
    high = high.masked_fill(~present, 0.)
    p25, center, p75 = (low + (high-low)*((idx % 4).double()/4)).split(1, -1)
    scale = torch.maximum((p75-p25)/1.349, _rms(y-center, seen)/4)
    return center, scale


def _divide(residual, scale, seen):
    y = residual / torch.where(scale > 0, scale, 1.)
    return torch.where(seen & (scale > 0), y.clamp(-30., 30.), 0.)


def normalize(x, seen):
    """Per-sensor positive-affine invariant view. Missing/constant => zero."""
    y, _, _ = _work(x, seen)
    c, scale = _stats(y, seen)
    return _divide(y-c, scale, seen)


def normalize_reference(x, seen, reference, reference_seen):
    """Use only preceding/independent support for RCA, masking per sensor.

    Empty reference channels fall back to the current subwindow. A constant
    reference retains its value as the center; only the scale falls back.
    """
    if (reference.shape != reference_seen.shape or reference.ndim != 3
            or reference.shape[:2] != x.shape[:2]):
        raise ValueError("RCA reference must have the same batch and channels")
    if reference.shape[-1] == 0:
        return normalize(x, seen)
    ref, origin, peak = _work(reference, reference_seen)
    c, scale = _stats(ref, reference_seen)
    delta = torch.where(seen, x.double()-origin, 0.)
    present = reference_seen.any(-1, keepdim=True)
    check((~present | delta.isfinite()).all(), "Overflow subtracting RCA reference")
    standardized = _divide(delta/torch.where(peak > 0, peak, 1.)-c, scale, seen)
    constant = _divide(delta, _rms(delta, seen)/4, seen)
    return torch.where(present, torch.where(peak > 0, standardized, constant), normalize(x, seen))


def _meta(mean, count, within, rate, stride):
    """Patch-level [batch,sensor,patch,4]. SSE is computed in normalized work units."""
    width = PATCH*stride
    weights = _groups(count, width)
    support = weights.sum(-1)
    if rate == 1:
        fraction = torch.ones_like(support, dtype=torch.float64)
    else:
        cells = _groups(mean, width)
        center = (weights*cells).sum(-1)/support.clamp_min(1)
        between = ((cells-center.unsqueeze(-1)).square()*weights).sum(-1)
        total = between+_groups(within, width).sum(-1)
        fraction = torch.where(total > 0, between/torch.where(total > 0, total, 1.), 1.)
    feat = torch.stack((torch.full_like(fraction, math.log2(rate)/5),
                        torch.full_like(fraction, math.log2(stride)/5),
                        support.double()/(width*rate), fraction), -1)
    return feat.masked_fill((support == 0).unsqueeze(-1), 0.)


class Grid(NamedTuple):
    x: torch.Tensor
    seen: torch.Tensor
    time: torch.Tensor
    rows: torch.Tensor
    metadata: dict
    rho: torch.Tensor
    span: torch.Tensor


def make_view(x, seen, clock, rows, *, rate=1, reference=None, reference_observed=None):
    """Physical slice aligned to global bin 0, including only real rows on the last bin.

    Public reference tensors [B,R,N] are transposed once at this boundary.
    """
    if rate not in RATES:
        raise ValueError("Unsupported external rate")
    span = rows.sum(-1, keepdim=True)
    if rate == 1:
        if reference is not None:
            mask = torch.isfinite(reference) if reference_observed is None else reference_observed.bool()
            y = normalize_reference(x, seen, reference.transpose(1,2), mask.transpose(1,2))
        else:
            if reference_observed is not None:
                raise ValueError("Reference mask without reference")
            y = normalize(x, seen)
        mean, count, within = None, seen, None
    else:
        if reference is not None or reference_observed is not None:
            raise ValueError("RCA references cannot be used for external downsampling")
        work, _, _ = _work(x, seen)
        z, obs = _groups(work, rate), _groups(seen, rate)
        count = obs.sum(-1)
        mean = z.sum(-1)/count.clamp_min(1)
        within = ((z-mean.unsqueeze(-1)).square()*obs).sum(-1)
        seen = count > 0
        y = normalize(mean, seen)
        size = _groups(rows, rate).sum(-1)
        clock = _groups(clock.masked_fill(~rows, 0.), rate).sum(-1)/size.clamp_min(1)
        rows = size > 0
    metadata = {s:_meta(mean, count, within, rate, s) for s in STRIDES}
    if rate == 1:
        rho = seen.any(1).double()
    else:
        r = metadata[1][..., 3].repeat_interleave(PATCH, -1)[..., :seen.shape[-1]]
        rho = (r*seen).sum(1)/seen.sum(1).clamp_min(1)
    return Grid(y, seen, clock, rows, metadata, rho, span)


def stack_pair(native, coarse):
    """Join differently sampled views strictly on the batch axis after normalization."""
    if native.x.shape != coarse.x.shape or native.x.size(0) != 1:
        raise ValueError("Joint pair execution requires equal grid shapes and one parent")
    def cat(name):
        return torch.cat((getattr(native,name),getattr(coarse,name)),0)
    hints = {s:torch.cat((native.metadata[s],coarse.metadata[s]),0) for s in STRIDES}
    return Grid(cat("x"),cat("seen"),cat("time"),cat("rows"),hints,cat("rho"),cat("span"))


def _mask_regions(seen, selected):
    if selected.dtype != torch.bool or selected.shape != (*seen.shape[:2], (seen.shape[-1]+PATCH-1)//PATCH):
        raise ValueError("Expected selection [B,N,P1] boolean")
    hidden = selected.repeat_interleave(PATCH, -1)[..., :seen.shape[-1]] & seen
    return hidden, seen & ~hidden


def reconstruction_count(batch, selected):
    """Count actual MSE coordinates before DDP reduction. CPU or GPU."""
    seen = batch["observed"] & batch["channel_valid"][:,None,:] & batch["row_valid"][:,:,None]
    hidden, visible = _mask_regions(seen.transpose(1,2), selected)
    x = batch["values"].transpose(1,2)
    hi = x.masked_fill(~visible, -torch.inf).amax(-1)
    lo = x.masked_fill(~visible, torch.inf).amin(-1)
    return (hidden.sum(-1) * (hi > lo)).sum()


class MaskedView(NamedTuple):
    x: torch.Tensor
    visible: torch.Tensor
    metadata: torch.Tensor
    query_valid: torch.Tensor
    target: torch.Tensor
    loss_observed_pad: torch.Tensor
    count: torch.Tensor


def masked_view(x, seen, selected):
    hidden, visible = _mask_regions(seen, selected)
    y, origin, peak = _work(x, visible)
    c, scale = _stats(y, visible)
    tokens = _divide(y-c, scale, visible)
    meta = _meta(None, visible, None, 1, 1)
    valid = _groups(seen, PATCH).any(-1)
    # Never use the clean statistics or let target scaling affect the input.
    eligible = seen & (peak > 0) & (scale > 0)
    raw = torch.where(eligible, x.double()-origin, 0.)
    check(raw.isfinite().all(), "Overflow subtracting reconstruction reference")
    target = _divide(raw/torch.where(peak > 0, peak, 1.)-c, scale, eligible)
    loss_obs = F.pad(eligible, (0, -seen.shape[-1] % PATCH))
    return MaskedView(tokens, visible, meta, valid, target.transpose(1,2), loss_obs, (eligible & hidden).sum())
