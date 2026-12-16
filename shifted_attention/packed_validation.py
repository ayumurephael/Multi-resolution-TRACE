"""Geometry-qualified, same-width batches for selection, calibration and test.

The number of training windows, training views, losses and the sampler are untouched.
The batch sampler yields absolute window IDs, never split or repeated windows.
"""
from collections import defaultdict
import math

import numpy as np

MAX_EVAL_BATCH = 8


def probe_sizes(t, n, cap_gib):
    """Additional powers of two to qualify at a given time/width boundary."""
    if t > 2048 or cap_gib < 14:
        return ()
    return tuple(b for b in (2, 4, MAX_EVAL_BATCH) if b*t*n <= 131072)


def pack_timings(rows, card):
    """Retain only measured shapes and all smaller successful batch sizes."""
    timings = {}
    for rec in rows:
        t, n = rec["t"], rec["n"]
        if not any(t <= mt and n <= mn for mt, mn in card["evaluation_limits"]):
            continue
        valid = {}
        by_size = {"1": rec["eval"], **rec.get("eval_packs", {})}
        for b in (1, 2, 4, MAX_EVAL_BATCH):
            obs = by_size.get(str(b))
            if not obs or not obs["ok"]:
                break
            ms = 1000. * obs["seconds"]
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError("invalid validation pack duration")
            valid[str(b)] = ms
        if valid:
            timings[f"{t}:{n}"] = valid
    if not timings:
        raise ValueError("device lacks a successful validation probe")
    return timings


def robust_pack_times(cards):
    """Reject isolated compilation outliers without ignoring sustained contention.

    The device factor is the median rank/reference time on medium/large packs.
    Singleton-only cards use all shared successful shapes if too few large ones ran.
    """
    table = defaultdict(list)
    for card in cards:
        for key, sizes in card["evaluation_packs"].items():
            for b, ms in sizes.items():
                table[key, b].append(ms)
    reference = {k: float(np.median(v)) for k,v in table.items()}
    for card in cards:
        samples, heavy = [], []
        for key, sizes in card["evaluation_packs"].items():
            t,n = map(int, key.split(":"))
            for b, ms in sizes.items():
                if len(table[key, b]) < 2:
                    continue
                factor = ms / reference[key, b]
                samples.append(factor)
                if t*n*int(b) >= 32768:
                    heavy.append(factor)
        factor = float(np.median(heavy if len(heavy) >= 4 else samples)) if samples else 1.
        factor = max(.25, min(4., factor))
        card["evaluation_cost_factor"] = factor
        for key, sizes in card["evaluation_packs"].items():
            for b, ms in list(sizes.items()):
                if len(table[key, b]) >= 3:
                    predicted = reference[key, b] * factor
                    sizes[b] = max(.75*predicted, min(1.33*predicted, ms))


def _eligible(cards, t, n):
    key = f"{t}:{n}"
    options = []
    for rank, card in enumerate(cards):
        if not any(t <= mt and n <= mn for mt, mn in card["evaluation_limits"]):
            continue
        costs = card["evaluation_packs"].get(key, {})
        if not costs:
            continue
        sizes = [(int(b), ms) for b, ms in costs.items()]
        if "1" not in costs or any(
                b not in (1, 2, 4, MAX_EVAL_BATCH) or not math.isfinite(ms) or ms <= 0
                for b, ms in sizes):
            raise ValueError(f"invalid packed-validation evidence on rank {rank}")
        # Use actual per-device milliseconds. A slow or low-memory rank need
        # not handle the same number of windows as an idle rank.
        options.append((rank, sorted(sizes, key=lambda pair: (pair[1]/pair[0], -pair[0]))))
    if not options:
        raise ValueError(f"No validated pack covers T={t}, N={n}")
    return options


def packed_plan(table, order, cards):
    """Greedy finish-time allocation within equal-width, near-length groups.

    Ties retain the previous index order. Right-padding is at most 25% of
    the shortest sequence or one native patch, whichever is larger.
    """
    order = np.asarray(order)
    buckets = defaultdict(list)
    for idx, t, n in zip(order, table["t"][order], table["n"][order]):
        t, n = int(t), int(n)
        if min(t, n) <= 0:
            raise ValueError("empty validation geometry")
        upper = max(256, 1 << (t-1).bit_length())
        buckets[upper, n].append((int(idx), t))

    costs = {key: _eligible(cards, *key) for key in buckets}
    loads = [0.] * len(cards)
    planned = [[] for _ in cards]
    def priority(key):
        opts = costs[key]
        return len(opts), -min(s[0][1]/s[0][0] for _, s in opts)
    for key in sorted(buckets, key=priority):
        rows = sorted(buckets[key], key=lambda pair: -pair[1])
        eligible = costs[key]
        i = 0
        while i < len(rows):
            count = min(len(rows) - i, MAX_EVAL_BATCH)
            while count > 1:
                low = rows[i + count - 1][1]
                if rows[i][1] - low <= max(8, low // 4):
                    break
                count -= 1
            best = None
            for rank, choices in eligible:
                b, ms = next(pair for pair in choices if pair[0] <= count)
                candidate = (loads[rank] + ms, rank, b)
                if best is None or candidate < best:
                    best = candidate
            finish, rank, b = best
            planned[rank].append([idx for idx, _ in rows[i:i+b]])
            loads[rank] = finish
            i += b
    actual = np.fromiter((idx for group in planned for batch in group for idx in batch), dtype=np.int64)
    if not np.array_equal(np.sort(actual), np.sort(order)):
        raise ValueError("packed validation changed the requested index set")
    return planned
