"""Strict TRACE checkpoint loading and window inference. Inputs use [time,channel]."""
from dataclasses import asdict
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from .assets import digest

EXPORT_FORMAT = "trace-diagnostic-v1"


def _drop_localizer(model):
    """Remove only evidence/ACER/GRU parameters. The entire fine point head is shared."""
    if not model.config.is_trace or model.config.aux_reconstruction:
        raise ValueError("A TSAD-only export requires TRACE without its reconstruction head")
    fields = ("evidence_compress", "root_score", "gru_cell", "gru_norm", "acer_qnorm", "acer_enorm",
              "acer_ffnorm", "acer_q", "acer_k", "acer_v", "acer_gate", "acer_out", "acer_lag", "acer_ff")
    if getattr(model.config, "occupancy", False):
        fields += tuple(k for k in ("acer_competition", "acer_receiver_ab") if hasattr(model, k))
    for name in fields:
        delattr(model, name)
    if any(name.startswith(("acer_", "gru_", "root_", "evidence_")) for name in model.state_dict()):
        raise RuntimeError("Unrecognized localization parameters; update the export contract")


def export_checkpoint(checkpoint, output, tasks="both"):
    """Convert a trusted training checkpoint into a strict, tensor-only diagnostic release."""
    if tasks not in ("both", "tsad"):
        raise ValueError("Expected 'both' or 'tsad'")
    if Path(checkpoint).resolve() == Path(output).resolve():
        raise ValueError("Export path cannot overwrite its source")
    predictor = Predictor(checkpoint, "cpu")
    if predictor.tsad_only:
        raise ValueError("Export from a complete checkpoint, not an existing TSAD-only release")
    model = predictor.model
    if tasks == "tsad":
        _drop_localizer(model)
    payload = dict(export_format=EXPORT_FORMAT, tasks=tasks, model_config=asdict(model.config),
                   checkpoint_sha256=digest(checkpoint), model=model.state_dict(),
                   parameter_count=sum(p.numel() for p in model.parameters()))
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


def starts(length, width, stride):
    if length <= 0 or not 0 < stride <= width:
        raise ValueError("expected a nonempty series and 0 < stride <= width")
    last = max(0, length - width)
    indices = list(range(0, last + 1, stride))
    if indices[-1] != last:
        indices.append(last)
    return indices


def normalizer(reference):
    center = np.zeros(reference.shape[1], dtype=np.float32)
    scale = np.ones_like(center)
    for j in range(len(center)):
        values = reference[:, j]
        values = values[np.isfinite(values)]
        if values.size:
            low, center[j], high = np.quantile(values, [0.25, 0.5, 0.75])
            if high - low >= 1e-3:
                scale[j] = max(1e-3, (high - low) / 1.349)
    return center, scale


class Predictor:
    def __init__(self, path, device, *, weights_only=False):
        from shifted_attention.config import ACERConfig, GainMultiResolutionConfig, config_from_checkpoint
        from shifted_attention.model import SRSA, SRSAACER
        self.device = torch.device(device)
        self.use_bfloat16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.precision = "bf16-matmul-fp32-state" if self.use_bfloat16 else "fp32"
        # Training snapshots contain Python/NumPy optimizer and RNG state. Only load trusted ones.
        from ._mr_trace_weights import NAME, SHA256, load_weights
        if Path(path).name == NAME or digest(path) == SHA256:
            ckpt = dict(model_config=asdict(GainMultiResolutionConfig()), model=load_weights(path))
        else:
            ckpt = torch.load(Path(path), map_location="cpu", weights_only=weights_only)
        config = dict(ckpt["model_config"])
        weights = ckpt["model"]
        cfg = config_from_checkpoint(config)
        self.is_mr = hasattr(cfg, "fusion_mode")
        self.tsad_only = False
        if "export_format" in ckpt:
            if (ckpt["export_format"] != EXPORT_FORMAT or ckpt.get("tasks") not in ("both", "tsad")
                    or cfg.aux_reconstruction):
                raise ValueError("Invalid diagnostic export contract")
            self.tsad_only = ckpt["tasks"] == "tsad"
        elif isinstance(cfg, GainMultiResolutionConfig):
            if not cfg.aux_reconstruction:
                raise ValueError("A fine-only GW-SRSA diagnostic release must declare its export format")
            if "contract" in ckpt:
                saved = ckpt["contract"]
                expected_loss = getattr(cfg, "joint_loss_version", cfg.loss_version)
                if ("model_config" not in saved or saved.get("loss_version") != expected_loss
                        or saved.get("decoder_version", cfg.decoder_version) != cfg.decoder_version):
                    raise ValueError("GW-SRSA checkpoint has an incompatible training contract")
        contract = ckpt.get("contract", {}).get("model_config")
        if contract is not None:
            contract_cfg = config_from_checkpoint(contract)
            if (cfg.architecture_id != contract_cfg.architecture_id
                    or getattr(cfg,"normalization_mode",None) != getattr(contract_cfg,"normalization_mode",None)):
                raise ValueError("checkpoint operator differs from its training contract")
            if cfg.is_trace:
                for key in ("evidence_mode","acer_iterations","update_mode","gru_hidden_size",
                            "gru_bias","gru_init","gru_precision","decoder_version"):
                    if getattr(cfg,key)!=getattr(contract_cfg,key):
                        raise ValueError(f"TRACE checkpoint differs from its training contract: {key}")
            if self.is_mr and cfg != contract_cfg:
                raise ValueError("Multi-resolution checkpoint differs from its training contract")
        self.is_acer = isinstance(cfg, ACERConfig)
        self.is_trace = cfg.is_trace
        self.model = (SRSAACER if self.is_acer else SRSA)(cfg)
        if self.tsad_only:
            _drop_localizer(self.model)
        self.model.load_state_dict(weights, strict=True)
        self.model.remove_reconstruction_head()
        if "export_format" in ckpt and sum(p.numel() for p in self.model.parameters()) != ckpt["parameter_count"]:
            raise ValueError("Export parameter count differs from its declared model")
        self.model.to(self.device).eval().requires_grad_(False)

    def outer_scores(self, observations, grid="six"):
        """Full-file context expansion. No labels, file name, reference prefix or timestamps."""
        if getattr(self.model.config, "occupancy", False):
            from .occupancy import detect
            if grid != "six":
                raise ValueError("The joint readout requires the six external grids")
            score,valid = detect(self.model, observations)
            return score.cpu().numpy(), valid.long().cpu().numpy()
        from .softplus import SixScaleSoftplus
        return SixScaleSoftplus(self.model, grid=grid).score_with_coverage(observations)

    @torch.inference_mode()
    def window(self, series, time, stats, *, tasks="both"):
        if self.tsad_only and tasks != "tsad":
            raise ValueError("TSAD-only release does not contain a localizer")
        if getattr(getattr(getattr(self, "model", None), "config", None), "occupancy", False):
            raise ValueError("Raw grids required. Use evaluation.occupancy.Predictor instead.")
        center, scale = stats
        valid = np.isfinite(series)
        values = np.where(valid, np.clip((series - center) / scale, -30, 30), 0)
        def tensor(x, dtype):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=self.device).unsqueeze(0)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bfloat16):
            result = self.model(tensor(values, torch.float32), tensor(valid, torch.bool),
                                tensor(time - time[0], torch.float64),
                                tensor(np.ones(series.shape[1], dtype=bool), torch.bool),
                                **({"tasks":tasks} if self.is_acer else {}))
        return {k: (v[0].float() if k.endswith("_logits") else v[0]).detach().cpu().numpy()
                for k, v in result.items()
                if k in ("root_logits", "root_valid", "anomaly_logits", "anomaly_valid")}

    def anomaly(self, series, time, first=0, ref=None, width=2048, stride=None):
        if stride is None:
            stride=512 if getattr(self,"is_trace",False) else 1024
        total = np.zeros(len(series) - first, dtype=np.float64)
        hits = np.zeros(len(total), dtype=np.int32)
        fixed = None if ref is None else normalizer(ref)
        for rel in starts(len(total), width, stride):
            a = first + rel
            b = min(len(series), a + width)
            stats = fixed if fixed is not None else normalizer(series[max(0, a-512):a])
            out = self.window(series[a:b], time[a:b], stats,
                              **({"tasks":"tsad"} if getattr(self,"is_acer",False) else {}))
            valid = out["anomaly_valid"].reshape(-1)
            logits = out["anomaly_logits"].reshape(-1)
            if not np.isfinite(logits[valid]).all():
                raise ValueError("nonfinite valid anomaly logits")
            total[rel:rel + b-a] += np.where(valid, logits, 0)
            hits[rel:rel + b-a] += valid
        mean = np.divide(total, hits, where=hits>0, out=np.zeros_like(total))
        return np.where(hits>0, 1/(1+np.exp(-np.clip(mean,-700,700))), 0), hits

    def root(self, series, time, a, b, ref=None):
        if self.tsad_only:
            raise ValueError("TSAD-only release does not contain a localizer")
        stats = normalizer(ref if ref is not None else series[max(0,a-512):a])
        score = np.zeros(series.shape[1])
        evidence = np.zeros(series.shape[1], dtype=bool)
        indices = starts(b-a, 512, 128)
        for rel in indices:
            begin, end = a + rel, min(b, a + rel + 512)
            out = self.window(series[begin:end], time[begin:end], stats,
                              **({"tasks":"rca"} if getattr(self,"is_acer",False) else {}))
            logits = out["root_logits"].reshape(-1).astype(np.float64)
            valid = out["root_valid"].reshape(-1)
            if not np.isfinite(logits[valid]).all():
                raise ValueError("nonfinite valid root logits")
            score = np.maximum(score, np.where(valid, 1/(1+np.exp(-np.clip(logits,-700,700))), 0))
            evidence |= valid
        return score, evidence, len(indices)
