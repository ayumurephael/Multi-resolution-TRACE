"""Public MR-TRACE inference. Compatible with the frozen 19k release."""
from functools import lru_cache
import os

import numpy as np
import torch

from ..config import GainMultiResolutionConfig
from ..model import SRSAACER
from ._mr_trace_weights import load_weights
from .softplus import SixScaleSoftplus


@lru_cache(maxsize=1)
def _load(device, checkpoint):
    weights = load_weights(checkpoint)
    with torch.random.fork_rng(devices=[]):
        model = SRSAACER(GainMultiResolutionConfig())
    model.load_state_dict(weights, strict=True)
    model.remove_reconstruction_head()
    return model.requires_grad_(False).eval().to(device)


def score(x, *, mode="level", overlap=12, device="auto", checkpoint=None):
    """Score a finite [T, C] array and return unscaled float64 scores of shape [T].

    Set mode="dual" to add the six-resolution first-difference scores.
    Set overlap=4 or 12 to select the support multiplier for both paths.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite [time, channels] array")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load(device, checkpoint or os.environ.get("MR_TRACE_WEIGHTS"))
    return SixScaleSoftplus(model, mode=mode, overlap=overlap).decision_function(x)
