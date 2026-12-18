"""MR-TRACE offline scoring on the original time axis."""

import numpy as np

SCALES = (1, 2, 4, 8, 16, 32)


def block_view(values, d):
    """Return direct d-point block means and the actual block centers.

    For the additional difference path use np.diff(pooled, axis=0) *after*
    pooling. Each path is normalized by the model one window at a time.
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


def _restore(scores, n, d, difference, width):
    """Maximum of the scores covering t in [center-width*d/2, center+width*d/2)."""
    if d == 1 and not difference:
        # Every level logit at native resolution already has a unique timestamp.
        return scores

    # For complete blocks ceil(center[j]) == (j+1)*d - offset.
    # For differences the center is halfway between adjacent block centers.
    # Integer t in cell i = (t + offset) // d receives scores[i-h:i+h].
    offset = 0 if difference else d - d // 2
    h = width // 2
    padded = np.pad(scores, h, constant_values=-np.inf)
    maxima = padded[:len(scores) + 1].copy()
    for shift in range(1, width):
        np.maximum(maxima, padded[shift:shift + len(maxima)], out=maxima)
    restored = np.repeat(maxima, d)[offset:offset + n]

    # A shortened final block moves the last anchor left. Its right edge
    # still covers the end of the series since h >= 2. Extend only the left.
    tail = n % d
    if tail:
        center = n - (tail + 1) / 2
        if difference:
            previous = n - tail - (d + 1) / 2
            center = (previous + center) / 2
        start = max(0, int(np.ceil(center)) - h * d)
        np.maximum(restored[start:], scores[-1], out=restored[start:])
    return restored


def _branch(logits, n, difference, width):
    total = np.zeros(n, dtype=np.float64)
    for d in SCALES:
        key = f"z{d}"
        length = (n + d - 1) // d - int(difference)
        z = np.asarray(logits[key], dtype=np.float64)
        if z.shape != (length,) or not np.isfinite(z).all():
            raise ValueError(f"{key} must contain {length} finite logits")
        scores = np.logaddexp(0.0, z)
        total += _restore(scores, n, d, difference, width)
    return total / len(SCALES)


def fuse(level, diff, n, width=12):
    """Return n unscaled anomaly scores for MR-TRACE.

    Each mapping holds one vector of window-averaged logits per resolution
    (z1 through z32). Pass diff=None for the level path alone. In dual mode
    return the sum of the two independently computed six-scale means.
    """
    if not isinstance(width, (int, np.integer)) or width not in (4, 12):
        raise ValueError("width must be 4 or 12")
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive sequence length")
    if diff is not None and n <= SCALES[-1]:
        raise ValueError("Dual mode needs at least two blocks at the coarsest resolution (n > 32)")
    scores = _branch(level, int(n), False, int(width))
    if diff is not None:
        scores += _branch(diff, int(n), True, int(width))
    return scores
