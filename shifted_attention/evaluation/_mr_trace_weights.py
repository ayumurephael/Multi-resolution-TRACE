"""Only explicit, config-bearing TRACE exports are eligible for the compact path."""
import os
import pickle
from pathlib import Path

import torch

from ..config import GainMultiResolutionConfig, config_from_checkpoint
from .inference import EXPORT_FORMAT


def _config(ckpt):
    if not isinstance(ckpt, dict) or ckpt.get("export_format") != EXPORT_FORMAT:
        return None
    cfg = config_from_checkpoint(ckpt["model_config"])
    if not isinstance(cfg, GainMultiResolutionConfig) or cfg.allow_test_fixture:
        return None
    state = ckpt["model"]
    tasks = ckpt.get("tasks")
    if (tasks not in {"tsad", "both"} or cfg.aux_reconstruction
            or any((name in state) != (tasks == "both") for name in ("root_theta", "root_bias"))
            or sum(v.numel() for v in state.values()) != ckpt["parameter_count"]):
        raise ValueError("Invalid TRACE export")
    return cfg


def release_config(path):
    """Inspect metadata without allocating tensors or unpickling optimizer objects."""
    try:
        payload = torch.load(path, weights_only=True, map_location="meta")
    except (RuntimeError, pickle.UnpicklingError, EOFError):
        return None
    return _config(payload)


def load_weights(path=None):
    path = path or os.environ.get("TRACE_WEIGHTS")
    if not path:
        raise ValueError("Provide a TRACE export via checkpoint= or TRACE_WEIGHTS")
    try:
        payload = torch.load(Path(path), weights_only=True, map_location="cpu")
    except (RuntimeError, pickle.UnpicklingError, EOFError) as exc:
        raise ValueError("Invalid TRACE export") from exc
    if _config(payload) is None:
        raise ValueError("Use an explicit production TRACE export, not bare legacy weights")
    return payload["model"]
