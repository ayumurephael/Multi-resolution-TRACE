"""Lossless pooled AP and calibration, with one sorted array for all strata.

Each record is little-endian uint64: exact nonnegative FP32 probability bits
in bits 32..63, stratum width in 9..24, mode in 1..8 and label in bit 0.
No score rounding, pre-binning, per-rank AP or per-chunk thresholding.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np


class FastScores:
    def __init__(self, path):
        self.file = Path(path).open("wb")

    def add(self, score, labels, width, mode):
        score = np.asarray(score, dtype="<f4")
        y = np.asarray(labels)
        if score.ndim != 1 or y.shape != score.shape:
            raise ValueError("Expected one binary label per probability")
        if not score.size:
            return
        if not np.isfinite(score).all() or np.any(score < 0) or np.any(score > 1):
            raise ValueError("Non-finite or out-of-range probability")
        if not 0 <= int(width) <= 65535 or not 0 <= int(mode) <= 255:
            raise ValueError("Stratum outside packed range")
        if y.dtype != np.bool_ and np.any((y != 0) & (y != 1)):
            raise ValueError("Labels must be binary")
        # Canonicalize -0.0 because SQLite groups it together with +0.0.
        data = (score.view("<u4") & 0x7fffffff).astype("<u8")
        data <<= 32
        data |= (int(width) << 9) | (int(mode) << 1)
        data |= y.astype("<u8", copy=False)
        self.file.write(memoryview(data).cast("B"))

    def flush(self):
        self.file.close()


class _Accumulator:
    def __init__(self, calibration=False):
        self.calibration = calibration
        self.known = self.positive = 0
        self.numerator = self.squared_error = 0.
        self.tail = None
        if calibration:
            self.bins = np.zeros((15, 3), dtype=np.float64)

    def _consume(self, bits, counts, positives):
        if not len(bits):
            return
        n = counts.astype(np.float64, copy=False)
        p = positives.astype(np.float64, copy=False)
        rank = self.known + np.cumsum(n)
        found = self.positive + np.cumsum(p)
        self.numerator += (p*found/rank).sum()
        self.known, self.positive = int(rank[-1]), int(found[-1])
        if self.calibration:
            s = bits.astype("<u4", copy=False).view("<f4").astype(np.float64)
            self.squared_error += (p*(1-s)**2 + (n-p)*s**2).sum()
            which = np.minimum((s*15).astype(int), 14)
            for column, weights in enumerate((n,p,n*s)):
                self.bins[:,column] += np.bincount(which, weights=weights, minlength=15)

    def add(self, bits, y):
        # Scores are already descending. Hold the final tie across chunks,
        # including a tie spanning arbitrarily many chunks and rank files.
        if not len(bits):
            return
        start = np.r_[0, 1 + np.flatnonzero(bits[1:] != bits[:-1])]
        s = bits[start]
        n = np.diff(np.r_[start, len(bits)])
        p = np.add.reduceat(y, start, dtype=np.int64)
        if self.tail is not None:
            old, total, hits = self.tail
            if old == s[0]:
                n[0] += total
                p[0] += hits
            else:
                self._consume(np.array([old]), np.array([total]), np.array([hits]))
        self.tail = (s[-1], n[-1], p[-1])
        self._consume(s[:-1], n[:-1], p[:-1])

    def finish(self):
        if self.tail is not None:
            self._consume(*(np.array([x]) for x in self.tail))
            self.tail = None
        result = dict(known=self.known, positive=self.positive,
                      ap=float(self.numerator/self.positive) if self.positive else None)
        if self.calibration:
            result.update(
                brier=float(self.squared_error/self.known) if self.known else None,
                ece=float(np.abs(self.bins[:,1]-self.bins[:,2]).sum()/self.known) if self.known else None,
                bins=[dict(lower=i/15, upper=(i+1)/15, count=int(n), positive=int(p),
                           mean_probability=float(q/n) if n else None,
                           positive_rate=float(p/n) if n else None) for i,(n,p,q) in enumerate(self.bins)])
        return result


def empty_summary(calibration=False):
    return _Accumulator(calibration).finish()


def summarize_scores(paths, *, chunk_rows=524288):
    """Read every file once, sort in place, then aggregate in bounded chunks."""
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    files = [(Path(p), Path(p).stat().st_size) for p in paths]
    if any(size % 8 for _, size in files):
        raise IOError("Partial packed probability record")
    data = np.empty(sum(size for _, size in files)//8, dtype="<u8")
    raw = memoryview(data).cast("B")
    offset = 0
    for path, size in files:
        with path.open("rb") as file:
            if file.readinto(raw[offset:offset+size]) != size or file.read(1):
                raise IOError(f"Packed score file changed: {path}")
        offset += size
    del raw
    data.sort(kind="quicksort")
    states = defaultdict(_Accumulator)
    states[None,None] = _Accumulator(True)
    reverse = data[::-1]
    for start in range(0, len(reverse), chunk_rows):
        block = reverse[start:start+chunk_rows]
        bits = (block >> 32).astype("<u4")
        labels = (block & 1).astype(np.uint8)
        states[None,None].add(bits, labels)
        for name, codes in (("width", (block >> 9).astype(np.uint16)),
                            ("mode", (block >> 1).astype(np.uint8))):
            for code in np.flatnonzero(np.bincount(codes)):
                selected = codes == code
                states[name,int(code)].add(bits[selected], labels[selected])
    return defaultdict(empty_summary, {k: state.finish() for k, state in states.items()})
