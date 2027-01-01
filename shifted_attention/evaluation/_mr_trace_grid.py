"""MR-TRACE(ZS) offline scoring on the original time axis."""

import numpy as np

from ._mr_trace_support import RATES as SCALES, _restore as _restore_grid, calibrate, support_scores


def block_view(values, d):
    """Return direct d-point block means and the actual block centers.

    Each path is normalized by the model one window at a time.
    """
    values = np.asarray(values, dtype=np.float32 if np.asarray(values).dtype == np.float32 else np.float64)
    start = np.arange(0, len(values), d)
    centers = (start + np.minimum(start + d, len(values)) - 1) * 0.5
    if d == 1:
        return values, centers
    finite = np.isfinite(values)
    sums = np.add.reduceat(np.where(finite, values, 0), start, axis=0, dtype=np.float64)
    counts = np.add.reduceat(finite, start, axis=0, dtype=np.int64)
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    return means.astype(values.dtype, copy=False), centers


def _restore(logits, n, d):
    """Restore a single grid for diagnostics only."""
    return _restore_grid(logits, d, n)


def calibrated_scores(level, n):
    """Calibrate the six pre-restoration vectors, without applying local support."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive sequence length")
    prefix = next((key for key in ("z", "s") if all(f"{key}{d}" in level for d in SCALES)), None)
    if prefix is None:
        raise ValueError("Expected a complete set of z1 ... z32 or s1 ... s32 logits")
    values = [np.asarray(level[f"{prefix}{d}"], dtype=np.float64) for d in SCALES]
    if values[0].shape != (n,):
        raise ValueError(f"Expected {n} native logits")
    return calibrate(values)


def fuse(level, observations, *, device="cpu"):
    """Replay MR-TRACE(ZS) from pre-restoration logits and the original signal.

    The final readout requires the retained [time, channels] observations.
    Call calibrated_scores(level, n) for a backbone-only diagnostic.
    """
    x = np.asarray(observations, dtype=np.float64)
    if x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite observations of shape [T] or [T, C]")
    return support_scores(x, calibrated_scores(level, len(x)), device=device)
