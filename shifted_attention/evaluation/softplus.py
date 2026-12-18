"""MR-TRACE retrospective scoring with support for historical checkpoints."""
import numpy as np
import torch

from ..config import ACERConfig, GainMultiResolutionConfig
from ._mr_trace_grid import _restore, block_view
from .inference import normalizer, starts

GRIDS = {"six": (1, 2, 4, 8, 16, 32), "native": (1,)}
WINDOW_SIZE = 2048
STEP_SIZE = 512


def normalize_window(window):
    """Per-channel median/IQR within a view window, never per patch or over a prefix."""
    observed = np.isfinite(window)
    if observed.all():
        low, median, high = np.quantile(window, [.25, .5, .75], axis=0)
        span = high - low
        center = median.astype(np.float32)
        scale = np.where(span >= 1e-3, np.maximum(1e-3, span / 1.349), 1.).astype(np.float32)
    else:
        center, scale = normalizer(window)
    filled = np.where(observed, window, center)
    return np.clip((filled - center) / scale, -30, 30), observed


class SixScaleSoftplus:
    """Run all internal branches on each view window. Native is an external-grid ablation."""

    def __init__(self, model, *, grid="six", mode="level", overlap=12):
        if model.training:
            raise ValueError("Call model.eval() before scoring")
        self.model = model
        self.device = next(model.parameters()).device
        if self.device.type not in ("cuda", "cpu"):
            raise ValueError("Expected CPU or CUDA")
        self.bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.forward_kwargs = {"tasks": "tsad"} if isinstance(model.config, ACERConfig) else {}
        self.resolutions = GRIDS[grid]
        self.use_max = isinstance(model.config, GainMultiResolutionConfig) and grid == "six"
        if mode not in ("level", "dual") or overlap not in (4, 12) or not isinstance(overlap, (int, np.integer)):
            raise ValueError("Expected mode level or dual and integer overlap 4 or 12")
        if not self.use_max and (mode != "level" or overlap != 12):
            raise ValueError("Non-default mode and overlap require six-grid MR-TRACE")
        self.mode = mode
        self.overlap = int(overlap)

    def _predict_batch(self, windows):
        values, masks = zip(*windows)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(values))).to(self.device)
        seen = torch.from_numpy(np.ascontiguousarray(np.stack(masks))).to(self.device)
        batch, length, channels = x.shape
        clock = torch.arange(length, dtype=torch.float64, device=self.device).expand(batch, -1)
        active = torch.ones(batch, channels, dtype=torch.bool, device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False):
            result = self.model(x, seen, clock, active, **self.forward_kwargs)
        z = result["anomaly_logits"].float().cpu().numpy()
        ok = result["anomaly_valid"].cpu().numpy()
        if z.shape != (batch, length) or not np.array_equal(ok, np.any(masks, axis=-1)):
            raise ValueError("Window output shape or observation coverage mismatch")
        if ok.dtype != np.bool_ or not np.isfinite(z[ok]).all():
            raise ValueError("Invalid window mask or non-finite valid logit")
        return z, ok

    def _view_logits(self, view):
        positions = starts(len(view), WINDOW_SIZE, STEP_SIZE)
        length = min(len(view), WINDOW_SIZE)
        total = np.zeros(len(view), dtype=np.float64)
        counts = np.zeros(len(view), dtype=np.int32)
        batch = min(12, max(1, 88 // view.shape[1]), len(positions)) if self.bf16 else 1
        index = 0
        while index < len(positions):
            current = positions[index:index + batch]
            windows = [normalize_window(view[t:t + length]) for t in current]
            windows.extend([windows[-1]] * (batch - len(current)))
            try:
                logits, valid = self._predict_batch(windows)
                if index == 0 and batch > 1:
                    single, _ = self._predict_batch(windows[:1])
                    if np.max(np.abs(single[0] - logits[0])) > 1e-6:
                        batch = max(1, batch // 2)
                        continue
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            # current omits the artificial padding copies of the last window.
            for start, z, ok in zip(current, logits, valid):
                total[start:start + length] += np.where(ok, z, 0.)
                counts[start:start + length] += ok
            index += len(current)
        mean = np.divide(total, counts, out=np.zeros_like(total), where=counts > 0)
        return mean, counts

    @torch.inference_mode()
    def score_with_coverage(self, observations, *, on_grid=None):
        """Optionally observe each grid after interpolation, before final masking."""
        x = np.asarray(observations, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or min(x.shape) < 1:
            raise ValueError("Expected non-empty [time, channels] observations")
        if self.mode == "dual" and len(x) <= 32:
            raise ValueError("Dual mode requires at least 33 time steps")
        total = np.zeros(len(x), dtype=np.float64)
        change = np.zeros_like(total) if self.mode == "dual" else None
        clock = np.arange(len(x))
        for r in self.resolutions:
            view, centers = block_view(x, r)
            logits, counts = self._view_logits(view)
            if r == 1:
                native_counts = counts
            if self.use_max:
                activated = np.where(counts > 0, np.logaddexp(0., logits), 0.)
                positive = _restore(activated, len(x), r, False, self.overlap)
                if on_grid is not None:
                    aligned = _restore(logits, len(x), r, False, self.overlap)
            else:
                aligned = np.interp(clock, centers, logits)
                positive = np.logaddexp(0., aligned)
            total += positive
            if on_grid is not None:
                on_grid(r, centers, logits, counts, aligned, positive)
            if change is not None:
                delta, hits = self._view_logits(np.diff(view, axis=0))
                # A missing transition cannot create positive anomaly evidence.
                activated = np.where(hits > 0, np.logaddexp(0., delta), 0.)
                change += _restore(activated, len(x), r, True, self.overlap)
        score = total / len(self.resolutions)
        if change is not None:
            score += change / len(self.resolutions)
        return np.where(native_counts > 0, score, 0.), native_counts

    def decision_function(self, observations):
        return self.score_with_coverage(observations)[0]
