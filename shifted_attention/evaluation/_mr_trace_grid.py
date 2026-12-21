"""MR-TRACE(ZS) offline scoring on the original time axis."""

import numpy as np

SCALES = (1, 2, 4, 8, 16, 32)


def block_view(values, d):
    """Return direct d-point block means and the actual block centers.

    Each path is normalized by the model one window at a time.
    """
    values = np.asarray(values, dtype=np.float32)
    start = np.arange(0, len(values), d)
    centers = (start + np.minimum(start + d, len(values)) - 1) * 0.5
    if d == 1:
        return values, centers
    finite = np.isfinite(values)
    sums = np.add.reduceat(np.where(finite, values, 0), start, axis=0, dtype=np.float64)
    counts = np.add.reduceat(finite, start, axis=0, dtype=np.int64)
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    return means.astype(np.float32), centers


def _restore(logits, n, d):
    """Use maximal logit over [center - 6d, center + 6d) on coarse grids."""
    if d == 1:
        return logits
    # For a complete block j, ceil(center[j]) is j*d + d//2.
    # Integer t in cell i = (t + d//2) // d gets logits[i-6:i+6].
    padded = np.pad(logits, 6, constant_values=-np.inf)
    maxima = padded[:len(logits) + 1].copy()
    for shift in range(1, 12):
        np.maximum(maxima, padded[shift:shift + len(maxima)], out=maxima)
    restored = np.repeat(maxima, d)[d // 2:d // 2 + n]
    # An incomplete last block shifts its center left. Its right edge
    # still covers the end, so extend only the left edge of its support.
    tail = n % d
    if tail:
        center = n - (tail + 1) / 2
        start = max(0, int(np.ceil(center)) - 6 * d)
        np.maximum(restored[start:], logits[-1], out=restored[start:])
    return restored


def _stats(x):
    """Block peak, log mean exp(x) and log mean exp(2x)."""
    peak = x.max()
    if abs(peak) < 300:
        u = np.exp(x)
        return peak, np.log(u.mean()), np.log((u * u).mean())
    u = np.exp(x - peak)
    return peak, peak + np.log(u.mean()), 2 * peak + np.log((u * u).mean())


def _softplus(x):
    return np.log1p(np.exp(x)) if np.max(x) < 700 else np.logaddexp(0., x)


def _fuse(z):
    """Pool six restored rows of logits from the input recording."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or len(z) != len(SCALES) or z.shape[1] == 0 or not np.isfinite(z).all():
        raise ValueError("Expected six finite, nonempty logit rows")
    scales = np.asarray(SCALES)
    # Eligibility uses each original grid length. Block statistics are
    # computed after restoring that grid to the common time axis.
    supported = (z.shape[1] + scales - 1) // scales >= 8 * 2048
    stats = np.zeros((len(SCALES), 3))
    for i in np.flatnonzero(supported):
        stats[i] = np.median([_stats(x) for x in np.array_split(z[i], 8)], axis=0)
    log_mean = stats[supported, 1]
    if log_mean.size and (log_mean.max() > 700 or np.exp(log_mean).mean() > 1.):
        peak = stats[:, 0, None]
        energy = (_softplus(stats[:, 2]) * supported)[:, None]
        release = np.exp(-np.maximum(0., z - peak))
        adjusted = z - np.maximum(0., peak) - energy * release
        return _softplus(adjusted).mean(axis=0)

    sd = z.std(axis=1)
    scale = np.maximum(1., sd / max(float(np.median(sd)), 1e-10))
    ordered = np.sort(_softplus(z / scale[:, None]), axis=0)
    return (ordered[1:-1].sum(axis=0) + .5 * (ordered[0] + ordered[-1])) / 5.


def fuse(level, n):
    """Score cached window-averaged logits keyed by z1, z2, ..., z32."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive sequence length")
    z = np.empty((len(SCALES), n), dtype=np.float64)
    for i, d in enumerate(SCALES):
        key = f"z{d}"
        length = (n + d - 1) // d
        logits = np.asarray(level[key], dtype=np.float64)
        if logits.shape != (length,) or not np.isfinite(logits).all():
            raise ValueError(f"{key} must contain {length} finite logits")
        z[i] = _restore(logits, n, d)
    return _fuse(z)
