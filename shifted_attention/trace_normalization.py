"""TRACE window units shared by training, validation and inference.

Torch: [batch, channel, time] after combining all validity masks.
NumPy: [batch, time, channel] for finite, contiguous deployment windows.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

VERSION = "trace-window-iqr-rms4-clip30-v1"


def _statistics(x, visible):
    """Median and max(IQR/1.349, RMS_about_median/4) on visible data only.

    Interpolate quantiles at (n-1)*q as NumPy does. Use FP64 even under
    autocast. Scaling the residual by its maximum before squaring preserves
    RMS for jumps in very small or large physical units.
    """
    n = visible.sum(-1, keepdim=True)
    last = (n - 1).clamp_min(0)
    index = torch.cat((last, 2 * last, 3 * last), -1)
    ordered = x.masked_fill(~visible, torch.inf).sort(dim=-1).values
    lo = ordered.gather(-1, index // 4).masked_fill(n == 0, 0.)
    hi = ordered.gather(-1, (index + 3) // 4).masked_fill(n == 0, 0.)
    q1, median, q3 = (lo + (hi - lo) * ((index % 4) * .25)).split(1, -1)
    dev = torch.where(visible, x - median, 0.)
    peak = dev.abs().amax(-1, keepdim=True)
    unit = dev / torch.where(peak > 0, peak, 1.)
    ms = unit.square().sum(-1, keepdim=True) / n.clamp_min(1)
    # sqrt(0) has an infinite derivative even if masked later.
    rms = peak * torch.where(peak > 0, ms, 1.).sqrt()
    return median, torch.maximum((q3 - q1) / 1.349, rms * .25)


def _apply(x, seen, center, scale, dtype):
    active = seen & (scale > 0)
    z = torch.where(active, x - center, 0.) / torch.where(scale > 0, scale, 1.)
    return z.clamp(-30., 30.).to(dtype)


def normalize(x, seen, *, dtype=torch.float32):
    """One common native grid for all three ATF scales. Constant windows map to zero."""
    x = x.double()
    return _apply(x, seen, *_statistics(x, seen), dtype)


def _regions(seen, selected, width):
    shape = (*seen.shape[:2], (seen.size(-1) + width - 1) // width)
    if selected.dtype != torch.bool or selected.shape != shape:
        raise ValueError("Expected reconstruction mask [B, C, P] boolean")
    hidden = selected.repeat_interleave(width, -1)[..., :seen.size(-1)] & seen
    return hidden, seen & ~hidden


def reconstruction_count(batch, selected, width):
    """Match masked_view's SSE eligibility before DDP sums scalar denominators."""
    obs = batch["observed"] & batch["channel_valid"][:, None, :] & batch["row_valid"][:, :, None]
    hidden, visible = _regions(obs.transpose(1, 2), selected, width)
    x = batch["values"].transpose(1, 2)
    hi = x.masked_fill(~visible, -torch.inf).amax(-1)
    lo = x.masked_fill(~visible, torch.inf).amin(-1)
    return (hidden.sum(-1) * (hi > lo)).sum()


def masked_view(x, seen, selected, width, *, dtype=torch.float32):
    """Fit exclusively on unhidden points. Targets are in those same units.

    Return visible input [B,C,T], targets [B,T,C] and padded SSE mask [B,C,P*w].
    A constant/empty visible reference cannot set a target unit. Its hidden
    coordinates do not enter either SSE or count. Hidden tokens remain queries.
    """
    hidden, visible = _regions(seen, selected, width)
    x = x.double()
    center, scale = _statistics(x, visible)
    inputs = _apply(x, visible, center, scale, dtype)
    target = _apply(x, hidden, center, scale, dtype).transpose(1, 2)
    measured = F.pad(hidden & (scale > 0), (0, -x.size(-1) % width))
    return inputs, target, measured


def numpy_stats(values, axis=0, keepdims=False):
    """Statistics for finite data. A zero scale means no variation, never a fixed unit."""
    x = np.asarray(values, dtype=np.float64)
    a, center, b = np.quantile(x, [.25, .50, .75], axis=axis, keepdims=True)
    diff = x - center
    peak = np.max(np.abs(diff), axis=axis, keepdims=True)
    relative = diff / np.where(peak > 0, peak, 1.)
    rms = peak * np.sqrt(np.mean(relative * relative, axis=axis, keepdims=True))
    scale = np.maximum((b - a) / 1.349, .25 * rms)
    if keepdims:
        return center, scale
    return center.squeeze(axis), scale.squeeze(axis)


def numpy_normalize(windows):
    """Equivalent FP64 reduction and FP32 output for dense deployment."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("TRACE requires finite, nonempty [B,T,C] inputs")
    c, s = numpy_stats(x, axis=1, keepdims=True)
    y = np.divide(x - c, s, out=np.zeros_like(x), where=s > 0)
    return np.ascontiguousarray(np.clip(y, -30., 30.), dtype=np.float32)
