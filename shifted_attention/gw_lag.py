"""Mass-conditioned donor trajectories and exact joint slot/time attention.

A receiving channel tile has a single distribution over *all* sources.
Support and confidence are never shared between heads or slots.
"""
import torch
from torch.utils.checkpoint import checkpoint

from .lag_vjp import backend_for, read_lag
from .srsa import _merge, _slices


def _trajectories(pi, null, vis, kv):
    # Layout the matrix rows in i,k order so that slot/time can be flattened
    # without a large transpose or a [B,H,K,I,N,P] time-dependent edge tensor.
    b, h, k, i, _ = pi.shape
    p = vis.size(-1)
    w = pi.transpose(2, 3).flatten(2, 3)
    mask = vis[:, None]
    mass = w @ mask.to(w.dtype)
    num = w @ torch.where(mask[..., None], kv, 0.).flatten(-2)
    den = mass + null.transpose(2, 3).reshape(b, h, i*k, 1) + 1.e-6
    live = mass > 0
    # Inactive trajectories have a defined zero backward, even for gradients
    # taken with respect to pi and null as independent variables.
    scale = torch.where(live, den.reciprocal(), 0.)
    mix = num.unflatten(-1, (p, kv.size(-1))) * scale[..., None]
    logg = torch.where(live, mass, 1.).log() - den.log()
    # Apply the mask once, before broadcasting into individual logit tiles.
    prior = logg.masked_fill(~live, -torch.inf)
    return mix.view(b, h, i, k*p, kv.size(-1)), prior.view(b, h, i, k*p)


def _logits(q, mixed, lag, prior):
    key, value = mixed.chunk(2, dim=-1)
    score = q @ key.transpose(-2, -1)
    score = torch.add(lag[None, :, None], score, alpha=q.shape[-1] ** -.5)
    return score + prior[..., None, :], value


def _one(q, mixed, lag, prior):
    logits, value = _logits(q, mixed, lag, prior)
    # One global tile. Set the all-empty logit row to zero before softmax.
    present = torch.isfinite(prior).any(-1)[..., None, None]
    prob = torch.where(present, logits, 0.).softmax(-1)
    return torch.where(present, prob @ value, 0.)


def _piece(q, mixed, lag, prior):
    logits, value = _logits(q, mixed, lag, prior)
    peak = logits.detach().amax(-1, keepdim=True)
    exp = (logits - torch.where(torch.isfinite(peak), peak, 0.)).exp()
    return peak, exp.sum(-1, keepdim=True), exp @ value


def _read(q, mixed, prior, bias, time_tile, source_tile, use_lag_vjp, remat):
    p = q.size(-2)
    r = bias.size(-1) // 2
    positions = torch.arange(p, device=q.device)
    key_pos = positions.repeat(mixed.size(-2) // p)
    single = key_pos.numel() <= source_tile
    parts = []
    for t in _slices(p, time_tile):
        state = None
        for j in _slices(key_pos.numel(), source_tile):
            ids = (positions[t, None] - key_pos[None, j]).clamp_(-r, r).add_(r)
            lag = read_lag(bias, ids) if use_lag_vjp else bias[:, ids]
            fn = _one if single else _piece
            args = q[..., t, :], mixed[..., j, :], lag, prior[..., j]
            part = checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False) if remat else fn(*args)
            state = part if state is None else _merge(*state, *part)
        if single:
            parts.append(state)
        else:
            _, mass, weighted = state
            parts.append(weighted / torch.where(mass > 0, mass, 1.))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=3)


def read_mixture(q, kv, pi, null, vis, bias, *, time_tile, source_tile, use_lag_vjp, remat):
    """Read [B,H,I,P,d] for one target tile. The caller masks invalid queries.

    q[B,H,I,P,d], kv[B,H,N,P,2d], pi[B,H,K,I,N], null[B,H,K,I],
    vis[B,N,P] and bias[H,2*r+1]. No re-normalization across donor subtiles.
    """
    remat = remat and torch.is_grad_enabled()
    dtype = torch.float64 if pi.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, kv, pi, null, bias = (x.to(dtype) for x in (q, kv, pi, null, bias))
        args = pi, null, vis, kv
        if remat:
            mixed, prior = checkpoint(_trajectories, *args, use_reentrant=False,
                                      preserve_rng_state=False)
        else:
            mixed, prior = _trajectories(*args)
        # Certified ABI only. Other torch/triton versions use the torch path,
        # with read_lag's original guard on the optional bias-only VJP.
        if (use_lag_vjp and q.is_cuda and dtype == torch.float32
                and q.size(-1) == 32 and pi.size(2) == 2 and bias.size(1) == 17
                and time_tile >= 32 and source_tile >= 32
                and q.size(0)*q.size(1)*q.size(2) <= 65535
                and not torch.are_deterministic_algorithms_enabled()
                and not torch._C._are_functorch_transforms_active()
                and backend_for(q.device) != "native"):
            from ._gw_lag_triton import fused_joint
            return fused_joint(q, mixed, prior, bias)
        return _read(q, mixed, prior, bias, time_tile, source_tile, use_lag_vjp, remat)
