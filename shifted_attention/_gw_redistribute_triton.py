"""Appendix C fast path. FP32, no TF32, no changes to the MM support.

One programme per (example, head, trajectory) handles the complete fitting
domain. The backward uses the self-adjoint additive residual projector, an
explicit VJP for the live row mass, and the symmetric cosine-Gram derivative.
The threshold comparison uses the same PyTorch reductions as the reference,
including their accumulation order. Discrete energy choices are not replayed.
"""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _projection(X, COUNT, ACTIVE, R, SCALE, DS, N, HK, W: tl.constexpr, VJP: tl.constexpr):
    f = tl.program_id(0)
    i = tl.arange(0, W)
    ids = f * N * N + i[:, None]*N + i[None, :]
    live = tl.load(ACTIVE + (f // HK)*N + i, i < N, other=0).to(tl.int1)
    n = tl.sum(live.to(tl.float32), 0)
    valid = (i[:, None] < N) & (i[None, :] < N)
    omega = live[:, None] & live[None, :] & (i[:, None] != i[None, :])
    cnt = tl.load(COUNT + ids, valid, other=0)
    missing = tl.sum(tl.sum((omega & (cnt == 0)).to(tl.int32), 1), 0)
    full = (n >= 3.) & (missing == 0)
    x = tl.load(X + ids, valid, other=0.)
    if VJP:
        # dH -> dR includes clamp_min's derivative at one and the equal
        # split across ties of amax(abs(R)). Save the unscaled R, not H.
        r = tl.load(R + ids, valid, other=0.)
        d = tl.load(SCALE + f)
        extremal = (tl.abs(r) == d).to(tl.float32)
        ties = tl.sum(tl.sum(extremal, 1), 0)
        radial = tl.sum(tl.sum(x*r, 1), 0) / (d * tl.maximum(1., ties))
        x = (x - tl.where(r < 0., -radial, radial) * extremal) / d
    t = tl.where(omega, x, 0.)
    mu = tl.sum(tl.sum(t, 1), 0) / tl.maximum(n*(n-1.), 1.)
    y = tl.where(omega, t-mu, 0.)
    rows, cols = tl.sum(y, 1), tl.sum(y, 0)
    den = tl.maximum(n*(n-2.), 1.)
    a = ((n-1.)*rows + cols) / den
    b = ((n-1.)*cols + rows) / den
    out = tl.where(omega & full, y - a[:, None] - b[None, :], 0.)
    if VJP:
        tl.store(DS + ids, out, valid)
    else:
        tl.store(R + ids, out, valid)
        tl.store(SCALE + f, tl.maximum(1., tl.max(tl.max(tl.abs(out), 1), 0)))


@triton.jit
def _weights(PI, R, SCALE, PENALTY, EXP, Y, DY, DBASE, DH, N, ROWS,
             W: tl.constexpr, M: tl.constexpr, VJP: tl.constexpr):
    row = tl.program_id(0)*M + tl.arange(0, M)
    j = tl.arange(0, W)
    ids = row[:, None]*N + j[None, :]
    valid = (row[:, None] < ROWS) & (j[None, :] < N)
    p = tl.load(PI + ids, valid, other=0.)
    if VJP:
        e = tl.load(EXP + ids, valid, other=0.)
    else:
        r = tl.load(R + ids, valid, other=0.)
        scale = tl.load(SCALE + row//N, row < ROWS, other=1.)
        g = tl.load(PENALTY + ids, valid, other=0.)
        e = tl.exp(r / scale[:, None] - g)
        tl.store(EXP + ids, e, valid)
    z = p * e
    mass = tl.sum(p, 1)
    denom = tl.sum(z, 1)
    d = tl.where(denom > 0., denom, 1.)
    q = mass / d
    if VJP:
        grad = tl.load(DY + ids, valid, other=0.)
        dm = tl.sum(grad*z, 1) / d
        dz = q[:, None] * (grad - dm[:, None])
        tl.store(DBASE + ids, dm[:, None] + dz*e, valid)
        tl.store(DH + ids, dz*z, valid)
    else:
        tl.store(Y + ids, q[:, None]*z, valid)


@triton.jit
def _gram(DOT, INV, C, G, NEG_DG, DT, RADIAL, N, ROWS,
          W: tl.constexpr, M: tl.constexpr, VJP: tl.constexpr):
    row = tl.program_id(0)*M + tl.arange(0, M)
    j = tl.arange(0, W)
    valid = (row[:, None] < ROWS) & (j[None, :] < N)
    ids = row[:, None]*N + j[None, :]
    rev = (row//N*N)[:, None]*N + j[None, :]*N + (row%N)[:, None]
    inv = tl.load(INV + row, row < ROWS, other=0.)
    other = tl.load(INV + (row//N*N)[:, None] + j[None, :], valid, other=0.)
    scale = inv[:, None]*other
    if VJP:
        # G=C^2 and C is the symmetrized Gram of normalized trajectories.
        # Input NEG_DG = PI^T @ dH. Combine both operands' derivatives.
        c = tl.load(C + ids, valid, other=0.)
        neg = tl.load(NEG_DG + ids, valid, other=0.) + tl.load(NEG_DG + rev, valid, other=0.)
        dc = -2.*neg*c
        tl.store(DT + ids, dc*scale, valid)
        tl.store(RADIAL + row, tl.sum(dc*c, 1)*inv*inv, row < ROWS)
    else:
        a = tl.load(DOT + ids, valid, other=0.)*scale
        b = tl.load(DOT + rev, valid, other=0.)*scale
        c = (a+b)*.5
        tl.store(C + ids, c, valid)
        tl.store(G + ids, c*c, valid)


@triton.jit
def _key_vjp(T, DT, KO, KEEP, LENGTH, RADIAL, DK, N, P,
             E: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, TILE)
    d = tl.arange(0, E)
    radial = tl.load(RADIAL + row)
    use_center = tl.load(KEEP + row).to(tl.int1)
    size = tl.load(LENGTH + row).to(tl.float32)
    # This reduction also handles flat keys, empty sources and ragged P.
    total = tl.full((E,), 0., tl.float32)
    for b in range(tl.cdiv(P, TILE)):
        p = b*TILE + idx
        t = ((row*P+p)*E)[:, None] + d[None, :]
        pos = ((row//N)*P+p)*N + row%N
        ok = tl.load(KO + pos, p < P, other=0).to(tl.int1)
        signal = tl.load(DT + t, p[:, None] < P, other=0.)
        raw = tl.load(T + t, p[:, None] < P, other=0.)
        dw = signal - raw*radial
        total += tl.sum(tl.where(ok[:, None], dw, 0.), 0)
    center = total / size
    for b in range(tl.cdiv(P, TILE)):
        p = b*TILE + idx
        t = ((row*P+p)*E)[:, None] + d[None, :]
        pos = ((row//N)*P+p)*N + row%N
        ok = tl.load(KO + pos, p < P, other=0).to(tl.int1)
        signal = tl.load(DT + t, p[:, None] < P, other=0.)
        raw = tl.load(T + t, p[:, None] < P, other=0.)
        dw = signal - raw*radial
        # K is already masked by _unit. Differentiate exactly the expression
        # mask*(K - sum(K)/length), including the derivative of sum(K).
        dk = tl.where(use_center, tl.where(ok[:, None], dw, 0.) - center[None, :], dw)
        tl.store(DK + pos[:, None]*E + d[None, :], dk, p[:, None] < P)


def _layout(s):
    b,h,k,n,_ = s.shape
    f = b*h*k
    w = triton.next_power_of_2(n)
    m = 512 // w
    return (f,), (triton.cdiv(f*n,m),), (n,h*k,w), (n,f*n,w,m)


def _native_decision(k, ko):
    # Exact reference-order threshold; no alternate reduction tree can
    # perturb the 1e-4 branch or turn a missing source into a valid one.
    length = ko.sum(3).clamp_min(1).to(k.dtype)
    center = k.sum(3) / length.unsqueeze(-1)
    v = (k-center.unsqueeze(3)).masked_fill(~ko.unsqueeze(-1),0.)
    keep = v.square().sum((3,5)) >= 1e-4*k.square().sum((3,5))
    w = torch.where(keep[...,None,:,None], v, k)
    t = w.transpose(3,4).flatten(-2).flatten(0,2)
    norm2 = t.square().sum(-1)
    inv = torch.where(norm2>0,norm2,1.).rsqrt()
    return t, inv, keep, length


class _Redistribute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, pi, k, ko, count, visible):
        if torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("Disable TF32 for the GW-SRSA route")
        with torch.cuda.device(s.device), torch.autocast("cuda", enabled=False):
            blocks, rows, par, args = _layout(s)
            active = visible.any(-1).contiguous()
            residual, scale = torch.empty_like(s), s.new_empty(blocks)
            _projection[blocks](s,count,active,residual,scale,s,*par,False,
                                num_warps=8 if s.size(-1)>64 else 4, enable_fp_fusion=False)
            t, inv, keep, length = _native_decision(k, ko)
            cosine, gram = torch.empty_like(s), torch.empty_like(s)
            dot = torch.bmm(t, t.mT)
            _gram[rows](dot,inv,cosine,gram,s,s,s,*args,False,num_warps=4,enable_fp_fusion=False)
            penalty = torch.bmm(pi.flatten(0,2),gram.flatten(0,2))
            exp, out = torch.empty_like(s), torch.empty_like(s)
            _weights[rows](pi,residual,scale,penalty,exp,out,s,s,s,*args,False,
                           num_warps=4,enable_fp_fusion=False)
        ctx.save_for_backward(pi, count, active, residual, scale, exp, cosine, gram, t,
                              inv, keep, length, ko)
        ctx.shape = k.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        pi,count,active,residual,scale,exp,cosine,gram,t,inv,keep,length,ko = ctx.saved_tensors
        blocks, rows, par, args = _layout(pi)
        with torch.cuda.device(pi.device), torch.autocast("cuda", enabled=False):
            dy = dy.contiguous()
            base, dh, ds = (torch.empty_like(pi) for _ in range(3))
            _weights[rows](pi,residual,scale,pi,exp,pi,dy,base,dh,*args,True,
                           num_warps=4,enable_fp_fusion=False)
            _projection[blocks](dh,count,active,residual,scale,ds,*par,True,
                                num_warps=8 if pi.size(-1)>64 else 4, enable_fp_fusion=False)
            u, g, grad = pi.flatten(0,2), gram.flatten(0,2), dh.flatten(0,2)
            dp = torch.baddbmm(base.flatten(0,2), grad, g.mT, alpha=-1.)
            neg = torch.bmm(u.mT, grad)
            dt, radial = torch.empty_like(neg), torch.empty_like(inv)
            _gram[rows](pi,inv,cosine,gram,neg,dt,radial,*args,True,num_warps=4,enable_fp_fusion=False)
            signal = torch.bmm(dt, t)
            dk = pi.new_empty(ctx.shape)
            p,n,e = ctx.shape[-3:]
            tile = 32 if p <= 32 else 128
            _key_vjp[(inv.numel(),)](t,signal,ko,keep,length,radial,dk,n,p,e,tile,
                                      num_warps=4,enable_fp_fusion=False)
        return ds, dp.view_as(pi), dk, None, None, None


def apply(s, pi, k, ko, count, visible):
    """Validate every flattened dimension before dispatch."""
    b,h,k_slots,n,j = s.shape
    if (j != n or pi.shape != s.shape or count.shape != s.shape
            or k.ndim != 6 or k.shape[:3] != (b,h,k_slots) or k.size(4) != n
            or ko.shape != k.shape[:-1] or visible.shape != (b,n,k.size(3))
            or min(k.shape) <= 0 or ko.dtype != torch.bool or visible.dtype != torch.bool
            or any(t.device != s.device for t in (pi,k,ko,count,visible))
            or max(s.numel(), k.numel()) >= 2**31):
        raise ValueError("Incorrect route correction geometry, mask or device")
    return _Redistribute.apply(s.contiguous(), pi.contiguous(), k, ko.contiguous(),
                               count.contiguous(), visible)
