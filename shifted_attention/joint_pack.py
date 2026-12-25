"""Coalesce independently masked windows on the batch axis of one rank."""
from functools import lru_cache
from itertools import combinations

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


def _stack(rows, t, n):
    target = {"t": t, "n": n, "p": (t+7)//8}
    def extend(key, x):
        sizes = tuple(target[axis] for axis in _AXES[key])
        if x.shape[1:] == sizes:
            return x
        widths = tuple(v for k, size in reversed(list(enumerate(sizes, 1)))
                       for v in (0, size-x.shape[k]))
        return pad(x, widths, value=0)
    return {key: torch.cat([extend(key, row[key]) for row in rows], 0) for key in rows[0]}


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
        result.append(("joint", _stack([item[1], work[j][1]], length, width)))
        skipped.add(j)
    return result


def _cost(t, n):
    # Integer proxy for dense work O(TN), temporal O(T^2 N) and routing O(T N^2).
    return t*n*(2048+t+16*n)


def _groups(shapes, limit):
    """Small exact partition over admitted rectangles, independent of labels."""
    dims = [(((t+7)//8)*8, n) for t,n in shapes]
    options = [[] for _ in dims]
    for size in range(2, min(4, len(dims))+1):
        for ids in combinations(range(len(dims)), size):
            ts, ns = zip(*(dims[k] for k in ids))
            t, n = max(ts), max(ns)
            area = size*t*n
            if area > limit or t > 4*min(ts) or n > 4*min(ns):
                continue
            # Enforce a utilization floor both for cells and for quadratic axes.
            cells = sum(a*b for a,b in zip(ts,ns))
            cost = sum(_cost(a,b) for a,b in zip(ts,ns))
            padded = size*_cost(t,n)
            if area > 2*cells or 2*padded > 5*cost:
                continue
            options[ids[0]].append((sum(1 << i for i in ids), ids, padded-cost))

    @lru_cache(maxsize=None)
    def best(mask):
        if not mask:
            return 0, 0, ()
        first = (mask & -mask).bit_length()-1
        count, penalty, groups = best(mask ^ (1 << first))
        optimum = count+1, penalty, ((first,),)+groups
        for bits, ids, extra in options[first]:
            if bits & mask == bits:
                count, penalty, groups = best(mask ^ bits)
                optimum = min(optimum, (count+1, penalty+extra, (ids,)+groups))
        return optimum

    result = best((1 << len(dims))-1)[2]
    best.cache_clear()
    return result


def pack_fast(work, budget):
    """Bounded 2–4-way packing after per-UID masking and global count preparation.

    The 65,536-cell ceiling applies to a whole padded batch. A shared encoder
    call with clean and masked rows therefore never exceeds 131,072 cells.
    Activation checkpointing still follows the actual combined geometry.
    """
    if budget < 1:
        return work
    limit = 65536
    pools = {}
    for i, (kind,row) in enumerate(work):
        if kind != "joint" or not row.keys() <= _AXES.keys():
            continue
        b,t,n = row["values"].shape
        if b != 1 or t > 2048 or 2*((t+7)//8)*8*n > limit:
            continue
        # Preserve the one-channel bypass and the N<=2 refinement exception.
        bucket = min(n,3), frozenset(row)
        pools.setdefault(bucket, []).append(i)
    batches = {}
    skip = set()
    for pool in pools.values():
        # Bound the bit-mask search even if a future scheduler sends all 24 to
        # one rank. The running order fixes the boundaries and breaks ties.
        for start in range(0, len(pool)-1, 10):
            slots = pool[start:start+10]
            shapes = [work[i][1]["values"].shape[1:] for i in slots]
            for group in _groups(shapes, limit):
                if len(group) == 1:
                    continue
                rows = [work[slots[j]][1] for j in group]
                t,n = map(max, zip(*(shapes[j] for j in group)))
                batches[slots[group[0]]] = ("joint", _stack(rows,t,n))
                skip.update(slots[j] for j in group[1:])
    return [batches.get(i, item) for i,item in enumerate(work) if i not in skip]
