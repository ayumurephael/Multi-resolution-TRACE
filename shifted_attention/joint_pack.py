"""Combine two small, independently masked joint windows on the batch axis."""
import torch
from torch.nn.functional import pad


# Coordinates are already drawn with the true UID and channel order. Padding
# extends neither labels, observation masks nor reconstruction support.
_AXES = {
    "values": "tn", "observed": "tn",
    "time": "t", "row_valid": "t", "Y": "t", "Y_known": "t", "ad": "t",
    "channel_valid": "n", "R": "n", "R_known": "n", "E": "n", "rca": "n",
    "canonical_channel_id": "n", "selected": "np",
}


def _join(a, b, t, n):
    target = {"t": t, "n": n, "p": (t+7)//8}
    def extend(key, x):
        sizes = tuple(target[axis] for axis in _AXES[key])
        if x.shape[1:] == sizes:
            return x
        widths = tuple(v for k, size in reversed(list(enumerate(sizes, 1)))
                       for v in (0, size-x.shape[k]))
        return pad(x, widths, value=0)
    return {key: torch.cat((extend(key, a[key]), extend(key, b[key])), 0) for key in a}


def pack_small(work, budget):
    """Return execution units without changing per-step denominators or assignments.

    Pair only singleton joint batches on this rank. The cell limit for both
    examples together follows activation_policy's direct-forward limits. The
    encoder checks the doubled size separately when coalescing masked views.
    Favor equal geometry and cap extra padding on both axes. Never move a
    univariate sample across the GW-SRSA single-sensor fast-path boundary.
    """
    if budget < 1:
        return work
    limit = (65536 if budget >= 12 else 32768 if budget >= 6
             else 8192 if budget >= 2 else 4096)
    candidates = {}
    for i, (kind, row) in enumerate(work):
        if kind != "joint" or not row.keys() <= _AXES.keys():
            continue
        b, t, n = row["values"].shape
        cells = ((t+7)//8)*8*n
        if b == 1 and t <= 2048 and 2*cells <= limit:
            candidates[i] = t, n, cells
    result = []
    skipped = set()
    for i, item in enumerate(work):
        if i in skipped:
            continue
        if i not in candidates:
            result.append(item)
            continue
        t, n, cells = candidates[i]
        choices = []
        for j, (s, m, other) in candidates.items():
            if j <= i or j in skipped or item[1].keys() != work[j][1].keys():
                continue
            if n != m and min(n, m) < 3:
                continue
            length, width = max(t, s), max(n, m)
            if width > 2*min(n, m) or length > 2*min(t, s):
                continue
            area = 2*((length+7)//8)*8*width
            if area <= limit and 2*area <= 3*(cells+other):
                choices.append((area-cells-other, j, length, width))
        if not choices:
            result.append(item)
            continue
        _, j, length, width = min(choices)
        result.append(("joint", _join(item[1], work[j][1], length, width)))
        skipped.add(j)
    return result
