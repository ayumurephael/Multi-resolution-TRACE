"""Streaming two-slot, 32-feature attention for GW-SRSA on SM90.

An independent program owns each query tile, then each donor tile. The VJP
avoids global floating-point atomics. No score matrix is saved. All dot
products use IEEE FP32, including the probability/value contraction.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _columns(KV, BIAS, PRIOR, group, head, block, u, d, P,
             W: tl.constexpr):
    # Split at slot boundaries even when P is not a multiple of W.
    blocks = tl.cdiv(P, W)
    slot = block // blocks
    base = (block % blocks) * W
    v = base + tl.arange(0, W)
    j = (group * 2 + slot) * P + v
    z = j[:, None] * 64 + d[None, :]
    mask = v < P
    k = tl.load(KV + z, mask[:, None], other=0.)
    val = tl.load(KV + z + 32, mask[:, None], other=0.)
    prior = tl.load(PRIOR + j, mask, other=-float('inf'))
    bucket = tl.minimum(16, tl.maximum(0, 8 + u[:, None] - v[None, :]))
    offset = tl.load(BIAS + head * 17 + bucket)
    return k, val, prior, offset, bucket, base


@triton.jit
def _scores(q, k, bias, prior, SCALE: tl.constexpr):
    dot = tl.dot(q, tl.trans(k), input_precision="ieee")
    return dot * SCALE + bias + prior[None, :]


@triton.jit
def _forward(Q, KV, BIAS, PRIOR, O, TOP, DEN, H, I, P,
             W: tl.constexpr, SCALE: tl.constexpr):
    block, g = tl.program_id(0), tl.program_id(1)
    h = (g // I) % H
    u = block * W + tl.arange(0, W)
    d = tl.arange(0, 32)
    row = g * P + u
    ix = row[:, None] * 32 + d[None, :]
    q = tl.load(Q + ix, (u < P)[:, None], other=0.)
    high = tl.full((W,), -float("inf"), tl.float32)
    den = tl.full((W,), 0., tl.float32)
    total = tl.full((W, 32), 0., tl.float32)
    for j in range(2 * tl.cdiv(P, W)):
        k, v, prior, lag, idx, start = _columns(KV, BIAS, PRIOR, g, h, j, u, d, P, W)
        logits = _scores(q, k, lag, prior, SCALE)
        new = tl.maximum(high, tl.max(logits, axis=1))
        origin = tl.where(new == -float("inf"), 0., new)
        adj = tl.exp(high - origin)
        e = tl.exp(logits - origin[:, None])
        total = total * adj[:, None] + tl.dot(e, v, input_precision="ieee")
        den = den * adj + tl.sum(e, axis=1)
        high = new
    safe = tl.where(den > 0., den, 1.)
    tl.store(O + ix, total / safe[:, None], (u < P)[:, None])
    tl.store(TOP + row, tl.where(den > 0., high, 0.), u < P)
    tl.store(DEN + row, safe, u < P)


@triton.jit
def _rows(Q, O, TOP, DEN, DO, g, u, d, P):
    row = g * P + u
    ix = row[:, None] * 32 + d[None, :]
    ok = u < P
    q = tl.load(Q + ix, ok[:, None], other=0.)
    top = tl.load(TOP + row, ok, other=0.)
    den = tl.load(DEN + row, ok, other=1.)
    do = tl.load(DO + ix, ok[:, None], other=0.)
    out = tl.load(O + ix, ok[:, None], other=0.)
    delta = tl.sum(do * out, axis=1)
    return q, top, den, do, delta


@triton.jit
def _prob_vjp(q, k, v, lag, prior, do, delta, top, den, u, P,
              SCALE: tl.constexpr):
    z = _scores(q, k, lag, prior, SCALE)
    p = tl.exp(z - top[:, None]) / den[:, None]
    p = tl.where((u < P)[:, None], p, 0.)
    dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    return p, p * (dp - delta[:, None])


@triton.jit
def _back_query(Q, KV, BIAS, PRIOR, O, TOP, DEN, DO, DQ, DB, H, I, P,
                W: tl.constexpr, SCALE: tl.constexpr):
    block, g = tl.program_id(0), tl.program_id(1)
    h = (g // I) % H
    u = block * W + tl.arange(0, W)
    d = tl.arange(0, 32)
    q, high, den, do, delta = _rows(Q, O, TOP, DEN, DO, g, u, d, P)
    dq = tl.full((W, 32), 0., tl.float32)
    db = tl.full((32,), 0., tl.float32)
    for j in range(2 * tl.cdiv(P, W)):
        k, v, prior, lag, idx, start = _columns(KV, BIAS, PRIOR, g, h, j, u, d, P, W)
        prob, dl = _prob_vjp(q, k, v, lag, prior, do, delta, high, den, u, P, SCALE)
        dq += tl.dot(dl, k, input_precision="ieee") * SCALE
        # Blocks far from the diagonal reduce to one clipped lag category.
        distance = start - block * W
        if tl.abs(distance) >= W + 7:
            edge = tl.where(distance > 0, 0, 16)
            db += tl.where(d == edge, tl.sum(tl.sum(dl, 1), 0), 0.)
        else:
            for s in tl.static_range(17):
                subtotal = tl.sum(tl.sum(tl.where(idx == s, dl, 0.), 1), 0)
                db += tl.where(d == s, subtotal, 0.)
    ix = (g * P + u[:, None]) * 32 + d[None, :]
    tl.store(DQ + ix, dq, (u < P)[:, None])
    tl.store(DB + (g * tl.cdiv(P, W) + block) * 17 + d, db, d < 17)


@triton.jit
def _back_source(Q, KV, BIAS, PRIOR, O, TOP, DEN, DO, DKV, DLOGG, H, I, P,
                 W: tl.constexpr, SCALE: tl.constexpr):
    block, g = tl.program_id(0), tl.program_id(1)
    h = (g // I) % H
    blocks = tl.cdiv(P, W)
    d = tl.arange(0, 32)
    v = (block % blocks) * W + tl.arange(0, W)
    j = (g * 2 + block // blocks) * P + v
    z = j[:, None] * 64 + d[None, :]
    valid = v < P
    k = tl.load(KV + z, valid[:, None], other=0.)
    val = tl.load(KV + z + 32, valid[:, None], other=0.)
    prior = tl.load(PRIOR + j, valid, other=-float("inf"))
    dk = tl.full((W, 32), 0., tl.float32)
    dv = tl.full((W, 32), 0., tl.float32)
    dg = tl.full((W,), 0., tl.float32)
    for t in range(blocks):
        u = t * W + tl.arange(0, W)
        q, high, den, do, delta = _rows(Q, O, TOP, DEN, DO, g, u, d, P)
        idx = tl.minimum(16, tl.maximum(0, 8 + u[:, None] - v[None, :]))
        lag = tl.load(BIAS + h * 17 + idx)
        prob, dl = _prob_vjp(q, k, val, lag, prior, do, delta, high, den, u, P, SCALE)
        dk += tl.dot(tl.trans(dl), q, input_precision="ieee") * SCALE
        dv += tl.dot(tl.trans(prob), do, input_precision="ieee")
        dg += tl.sum(dl, axis=0)
    tl.store(DKV + z, dk, valid[:, None])
    tl.store(DKV + z + 32, dv, valid[:, None])
    tl.store(DLOGG + j, dg, valid)


class _LagAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, prior, bias):
        b, h, i, p, d = q.shape
        w = 32
        with torch.cuda.device(q.device):
            out = torch.empty_like(q)
            top = torch.empty(q.shape[:-1], device=q.device, dtype=q.dtype)
            den = torch.empty_like(top)
            _forward[(triton.cdiv(p, w), b*h*i)](
                q, kv, bias, prior, out, top, den, h, i, p, w, d**-.5, num_warps=4)
        ctx.save_for_backward(q, kv, bias, prior, out, top, den)
        ctx.width = w
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, kv, bias, prior, out, top, den = ctx.saved_tensors
        b, h, i, p, d = q.shape
        w = ctx.width
        blocks = triton.cdiv(p, w)
        with torch.cuda.device(q.device):
            dq, dkv, dg = (torch.empty_like(t) for t in (q, kv, prior))
            db = torch.empty((b, h, i, blocks, 17), device=q.device, dtype=q.dtype)
            args = q, kv, bias, prior, out, top, den, grad.contiguous()
            _back_query[(blocks, b*h*i)](*args, dq, db, h, i, p, w, d**-.5, num_warps=4)
            _back_source[(2*blocks, b*h*i)](*args, dkv, dg, h, i, p, w, d**-.5, num_warps=4)
        return dq, dkv, dg, db.sum((0, 2, 3))


def fused_joint(q, kv, prior, bias):
    return _LagAttention.apply(q.contiguous(), kv.contiguous(), prior.contiguous(), bias.contiguous())
