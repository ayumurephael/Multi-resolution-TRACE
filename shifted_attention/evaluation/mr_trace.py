"""Frozen MR-TRACE(ZS) 19k for univariate and multivariate anomaly detection."""
import os
import threading
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import torch

from ._mr_trace import build_model, normalize_windows
from ._mr_trace_support import RATES, calibrate, support_scores
from ._mr_trace_weights import load_weights


class _Executions:
    """Bounded shape-specific programs for one immutable detector, never score caches."""
    def __init__(self):
        self.graphs = OrderedDict()
        self.seen = OrderedDict()
        self.disabled = OrderedDict()
        self.stream = None
        self.lock = threading.RLock()
        self.limit = 12
        self.budget = 3 * (1 << 30)

    def discard(self, shape):
        self.graphs.pop(shape, None)
        self.disabled[shape] = True
        if len(self.disabled) > 96:
            self.disabled.popitem(last=False)

    def _reserve(self, size):
        while self.graphs and (len(self.graphs) >= self.limit or
                               sum(item[3] for item in self.graphs.values()) + size > self.budget):
            self.graphs.popitem(last=False)

    def forward(self, reader, x, requested):
        shape = tuple(x.shape)
        # Preserve the first call for a new short geometry as an eager reference.
        # Long recordings benefit from capture on the first batch.
        if shape in self.graphs:
            self.graphs.move_to_end(shape)
            graph, static, result, _ = self.graphs[shape]
            static.copy_(x)
            graph.replay()
            return result.float().cpu().numpy()
        if shape in self.disabled or (not requested and shape not in self.seen):
            self.seen[shape] = True
            if len(self.seen) > 96:
                self.seen.popitem(last=False)
            return reader._call(x.to(reader.device)).float().cpu().numpy()
        with torch.cuda.device(reader.device):
            # Warm up and capture on a side stream. Verify the replay on
            # the same input. The output has to reach the host before reuse.
            self._reserve(0)
            before = torch.cuda.memory_reserved()
            static = x.to(reader.device)
            if self.stream is None:
                self.stream = torch.cuda.Stream()
            stream = self.stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                eager = reader._call(static)
            torch.cuda.current_stream().wait_stream(stream)
            if torch.cuda.mem_get_info()[0] < 4 * (1 << 30):
                return eager.float().cpu().numpy()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    result = reader._call(static)
                finally:
                    graph.capture_end()
            graph.replay()
            if not torch.equal(eager, result):
                self.discard(shape)
                return eager.float().cpu().numpy()
            size = max(1, torch.cuda.memory_reserved() - before)
            self._reserve(size)
            if size <= self.budget:
                self.graphs[shape] = graph, static, result, size
            else:
                self.discard(shape)
            return result.float().cpu().numpy()


class _Reader:
    def __init__(self, device, checkpoint, univariate):
        self.device = torch.device(device)
        self.model = build_model(load_weights(checkpoint), univariate=univariate).to(self.device)
        self.bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.plans = _Executions()
        # StateLinear multiplies in BF16 already. Cache exactly that operand
        # on Hopper. Bias, residual, routing and normalization remain FP32.
        self.hopper = self.bf16 and torch.cuda.get_device_capability(self.device)[0] == 9
        if self.hopper:
            for layer in self.model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.weight = torch.nn.Parameter(
                        layer.weight.to(torch.bfloat16), requires_grad=False)

    def _call(self, tensor):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False):
            return self.model(tensor)

    def _predict(self, batch, capture):
        x = torch.from_numpy(batch)
        if not self.bf16 or (not self.hopper and not capture):
            return self._call(x.to(self.device)).float().cpu().numpy()
        with self.plans.lock, torch.cuda.device(self.device):
            try:
                return self.plans.forward(self, x, capture)
            except (RuntimeError, ArithmeticError):
                self.plans.discard(tuple(x.shape))
                return self._call(x.to(self.device)).float().cpu().numpy()

    def view(self, x):
        n, channels = x.shape
        size = min(n, 2048)
        starts = list(range(0, n - size + 1, 512))
        if starts[-1] != n - size:
            starts.append(n - size)
        batch = min(len(starts), 12, max(1, 88 // channels)) if self.bf16 else 1
        graph = self.bf16 and size == 2048 and len(starts) >= 4 * batch
        total = np.zeros(n, dtype=np.float64)
        count = np.zeros(n, dtype=np.int32)
        i = 0
        single = None
        while i < len(starts):
            indices = starts[i:i+batch]
            windows = [x[j:j+size] for j in indices]
            pack = normalize_windows(np.stack(windows + [windows[-1]] * (batch - len(indices))))
            try:
                # A retry only changes batch geometry. Its first window and
                # normalization remain identical until i advances.
                z = single if i == 0 and batch == 1 and single is not None else self._predict(pack, graph)
                if i == 0 and batch > 1:
                    if single is None:
                        single = self._predict(pack[:1], False)
                    if np.max(np.abs(single[0] - z[0])) > 1e-6:
                        batch //= 2
                        continue
            except (RuntimeError, ArithmeticError) as error:
                if graph:
                    graph = False
                    continue
                if not isinstance(error, torch.cuda.OutOfMemoryError) or batch == 1:
                    raise
                batch //= 2
                continue
            for start, values in zip(indices, z):
                total[start:start+size] += values
                count[start:start+size] += 1
            i += len(indices)
        return total / count

    @torch.inference_mode()
    def score(self, x):
        raw = []
        for d in RATES:
            if d == 1:
                pooled = x
            else:
                starts = np.arange(0, len(x), d)
                ends = np.minimum(starts + d, len(x))
                sums = np.add.reduceat(x, starts, axis=0, dtype=np.float64)
                pooled = (sums / (ends - starts)[:, None]).astype(np.float32)
            raw.append(self.view(pooled))
        result = support_scores(x, calibrate(raw), device=self.device)
        if not np.isfinite(result).all():
            raise FloatingPointError("MR-TRACE(ZS) returned nonfinite scores")
        return result


@lru_cache(maxsize=1)
def _load(device, checkpoint, univariate):
    return _Reader(device, checkpoint, univariate)


def load_reader(device, checkpoint, univariate):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return _load(device, checkpoint or os.environ.get("MR_TRACE_WEIGHTS"), univariate)


def score(x, *, device="auto", checkpoint=None):
    """Score a finite [T] or [T, C] array and return float64 scores of shape [T]."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite [time, channels] array")
    return load_reader(device, checkpoint, x.shape[1] == 1).score(x)
