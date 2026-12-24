"""Read shared evidence with channel competition followed by temporal normalization."""

import torch
from torch.autograd.function import once_differentiable


def _check(q, k, v, rx, ev, lag, start):
    if q.ndim != 5 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("expected Q[B,H,N,U,D], K/V[B,H,P,D]")
    b, h, n, u, d = q.shape
    p = k.shape[2]
    if (min(b, h, n, u, d, p) < 1 or k.shape != (b, h, p, d)
            or rx.shape != (b, n, u) or ev.shape != (b, p)
            or lag.ndim != 2 or lag.shape[0] != h or lag.shape[1] % 2 != 1
            or start < 0 or start + u > p):
        raise ValueError("incorrect receiver, evidence, lag, or patch geometry")
    if rx.dtype != torch.bool or ev.dtype != torch.bool:
        raise ValueError("expected boolean receiver/evidence masks")
    if any(t.device != q.device for t in (k, v, rx, ev, lag)):
        raise ValueError("all tensors must share a device")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q/K/V must use the same dtype")


def _tile_terms(q, k, rx, ev, lag, p0, v0):
    rad = lag.shape[-1] // 2
    target = torch.arange(p0, p0 + q.shape[-2], device=q.device)
    source = torch.arange(v0, v0 + k.shape[-2], device=q.device)
    index = (target[:, None] - source).clamp(-rad, rad) + rad
    valid = rx[:, None, :, :, None] & ev[:, None, None, None, :]
    score = torch.einsum("bhnud,bhvd->bhnuv", q, k) * q.shape[-1] ** -0.5
    safe = torch.where(valid.any(2, keepdim=True), score.masked_fill(~valid, -torch.inf), 0.)
    log_beta = safe.log_softmax(2).masked_fill(~valid, -torch.inf)
    return log_beta, log_beta + lag[:, index][None, :, None], valid, index


def _dense(q, k, v, rx, ev, lag, start, with_lse=False):
    _, scores, valid, _ = _tile_terms(q, k, rx, ev, lag, start, 0)
    safe = torch.where(valid.any(-1, keepdim=True), scores, 0.)
    weights = safe.softmax(-1).masked_fill(~valid, 0.)
    ctx = torch.einsum("bhnuv,bhvd->bhnud", weights, v)
    if with_lse:
        lse = torch.where(valid.any(-1), safe.logsumexp(-1), 0.)
        return ctx, lse
    return ctx


def slot_reference(q, k, v, query_valid, evidence_valid, lag_table, query_start=0):
    """Differentiable dense reference intended for small shapes."""
    _check(q, k, v, query_valid, evidence_valid, lag_table, query_start)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    with torch.autocast(q.device.type, enabled=False):
        return _dense(q.to(dtype), k.to(dtype), v.to(dtype), query_valid, evidence_valid,
                      lag_table.to(dtype), query_start).to(q.dtype)


def _tiles(size, tile):
    for first in range(0, size, tile):
        yield slice(first, min(first + tile, size))


class _Tiled(torch.autograd.Function):
    """Bounded working set: each score tile spans all N but at most 16 target times."""

    @staticmethod
    def forward(ctx, q, k, v, rx, ev, lag, start, key_tile, with_lse):
        out = torch.zeros_like(q)
        max_row = torch.zeros_like(q[..., 0])
        sum_row = torch.ones_like(max_row)
        for u in _tiles(q.shape[-2], 16):
            top = torch.full_like(q[..., u, 0], -torch.inf)
            mass = torch.zeros_like(top)
            accum = torch.zeros_like(q[..., u, :])
            for j in _tiles(k.shape[-2], key_tile):
                _, ell, _, _ = _tile_terms(q[..., u, :], k[..., j, :], rx[..., u], ev[:, j],
                                           lag, start + u.start, j.start)
                updated = torch.maximum(top, ell.amax(-1))
                origin = torch.where(updated.isfinite(), updated, 0.)
                rescale = (top - origin).exp()
                tile_weight = (ell - origin[..., None]).exp()
                accum = (rescale[..., None] * accum
                         + torch.einsum("bhnuv,bhvd->bhnud", tile_weight, v[..., j, :]))
                mass = rescale * mass + tile_weight.sum(-1)
                top = updated
            max_row[..., u] = torch.where(mass > 0, top, 0.)
            sum_row[..., u] = mass.clamp_min(1.)
            out[..., u, :] = accum / sum_row[..., u, None]
        ctx.save_for_backward(q, k, v, rx, ev, lag, max_row, sum_row, out)
        ctx.start, ctx.key_tile = start, key_tile
        return (out, max_row + sum_row.log()) if with_lse else out

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient, grad_lse=None):
        q, k, v, rx, ev, lag, top, mass, out = ctx.saved_tensors
        dq, dk, dv, db = (torch.zeros_like(x) for x in (q, k, v, lag))
        multiple = (ev.sum(-1) > 1)[:, None, None, None, None]
        scale = q.shape[-1] ** -0.5
        with torch.autocast(q.device.type, enabled=False):
            for u in _tiles(q.shape[-2], 16):
                x, g = q[..., u, :], gradient[..., u, :]
                delta = (g * out[..., u, :]).sum(-1)
                for j in _tiles(k.shape[-2], ctx.key_tile):
                    log_beta, ell, _, idx = _tile_terms(
                        x, k[..., j, :], rx[..., u], ev[:, j], lag, ctx.start + u.start, j.start)
                    w = (ell - top[..., u, None]).exp() / mass[..., u, None]
                    gv = torch.einsum("bhnud,bhvd->bhnuv", g, v[..., j, :])
                    # d logsumexp(log_beta + lag) / d log_beta = alpha.
                    # A singleton evidence axis removes only the content derivative.
                    d_time = torch.where(multiple, w * (gv - delta[..., None]), 0.)
                    if grad_lse is not None:
                        d_time = d_time + w * grad_lse[..., u, None]
                    sum_channels = d_time.sum(2)
                    da = d_time - log_beta.exp() * sum_channels[:, :, None]
                    dq[..., u, :] += scale * torch.einsum("bhnuv,bhvd->bhnud", da, k[..., j, :])
                    dk[..., j, :] += scale * torch.einsum("bhnuv,bhnud->bhvd", da, x)
                    dv[..., j, :] += torch.einsum("bhnuv,bhnud->bhvd", w, g)
                    db.scatter_add_(1, idx.flatten().expand(q.shape[1], -1),
                                    sum_channels.sum(0).flatten(1))
        return dq, dk, dv, None, None, db, None, None, None


def slot_attention(q, k, v, query_valid, evidence_valid, lag_table, query_start=0,
                   *, backend="auto", key_tile=32):
    """All receiving channels in one call; evidence K/V are shared across receivers."""
    _check(q, k, v, query_valid, evidence_valid, lag_table, query_start)
    if key_tile < 1 or backend not in ("auto", "dense", "tiled", "triton"):
        raise ValueError("invalid slot attention backend or tile size")
    if backend == "dense":
        return slot_reference(q, k, v, query_valid, evidence_valid, lag_table, query_start)
    if backend == "triton" or (backend == "auto" and q.is_cuda):
        if (not q.is_cuda or q.dtype not in (torch.float32, torch.bfloat16)
                or q.shape[2] > 128 or q.shape[-1] > 128 or lag_table.shape[-1] > 33
                or torch.cuda.get_device_capability(q.device)[0] < 8):
            raise ValueError("CUDA slot backend requires SM80+, FP32/BF16, N<=128, D<=128 and lag<=33")
        from .acer_slot_triton import triton_slot
        return triton_slot(q, k, v, query_valid, evidence_valid, lag_table, query_start, key_tile)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    with torch.autocast(q.device.type, enabled=False):
        return _Tiled.apply(q.to(dtype), k.to(dtype), v.to(dtype), query_valid, evidence_valid,
                            lag_table.to(dtype), query_start, key_tile, False).to(q.dtype)


def strength_offset(rx, ev, lag, start=0):
    """log N_u - logsumexp_v b[u-v] and the mask for meaningful competition.

    Collapse evidence into the clipped lag table's (2R+1) bins exactly. A prefix
    sum counts valid evidence in the two tails and each interior singleton bin.
    This small differentiable prior is shared by all receiver strips and rounds.
    No [U,P] table is needed, even when U spans the whole record.
    """
    r, p = lag.size(1) // 2, ev.size(1)
    target = torch.arange(start, start + rx.size(-1), device=rx.device)[:, None]
    v = target + r - torch.arange(2*r+1, device=rx.device)
    lo, hi = v.clamp(0, p), (v + 1).clamp(0, p)
    lo[:, -1] = 0
    hi[:, 0] = p
    cumulative = torch.nn.functional.pad(ev.cumsum(1, dtype=torch.int32), (1, 0))
    counts = cumulative[:, hi] - cumulative[:, lo]
    log_count = counts.clamp_min(1).to(lag.dtype).log().masked_fill(counts == 0, -torch.inf)
    present = ev.any(1)
    prior = lag[None, :, None, :] + log_count[:, None]
    normalizer = torch.where(present[:, None, None, None], prior, 0.).logsumexp(-1)
    n = rx.sum(1, keepdim=True)
    offset = n.clamp_min(1).to(lag.dtype).log()[:, None] - normalizer[:, :, None]
    # For N=1 the exact log mass is zero for every head. Eliminate cancellation.
    live = (rx & (n > 1) & present[:, None, None])[:, None]
    return offset, live


def slot_with_mass(q, k, v, query_valid, evidence_valid, lag_table, query_start=0,
                   *, backend="auto", key_tile=32, offset_and_mask=None):
    """Return the original slot context and D = log(N sum_v prior_v beta_iv).

    The second result stays FP32 (FP64 for derivative tests). Gradients of its
    first log partition are accumulated in the streamed attention VJP. The
    clipped-lag partition contributes its own negative VJP through autograd.
    """
    rx, ev = query_valid, evidence_valid
    _check(q, k, v, rx, ev, lag_table, query_start)
    if key_tile < 1 or backend not in ("auto", "dense", "tiled", "triton"):
        raise ValueError("invalid slot attention backend or tile size")
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    with torch.autocast(q.device.type, enabled=False):
        lag = lag_table.to(dtype)
        if offset_and_mask is None:
            offset_and_mask = strength_offset(rx, ev, lag, query_start)
        offset, live = offset_and_mask
        if backend == "auto":
            backend = ("triton" if q.is_cuda and q.dtype in (torch.float32, torch.bfloat16)
                       and q.size(2) <= 128 and q.size(-1) <= 128 and lag.size(1) <= 33
                       and torch.cuda.get_device_capability(q.device)[0] >= 8 else "tiled")
        if backend == "triton":
            if (not q.is_cuda or q.dtype not in (torch.float32, torch.bfloat16)
                    or q.size(2) > 128 or q.size(-1) > 128 or lag.size(1) > 33
                    or torch.cuda.get_device_capability(q.device)[0] < 8):
                raise ValueError("CUDA slot requires SM80+, FP32/BF16, N<=128, D<=128, lag<=33")
            from .acer_slot_triton import triton_slot
            ctx, lse = triton_slot(q, k, v, rx, ev, lag, query_start, key_tile, with_lse=True)
        else:
            args = q.to(dtype), k.to(dtype), v.to(dtype), rx, ev, lag, query_start
            if backend == "dense":
                ctx, lse = _dense(*args, with_lse=True)
            else:
                ctx, lse = _Tiled.apply(*args, key_tile, True)
        return ctx.to(q.dtype), torch.where(live, lse + offset, 0.)
