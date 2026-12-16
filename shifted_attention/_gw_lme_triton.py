"""Exact common-position LME for normalized FP32 route vectors (CUDA).

Use UnitLMECuda.apply in place of _UnitLME.apply on supported devices.
The caller must disable TF32. Pair dot products are cuBLAS FP32 BMMs.
All slots, heads, masks and the exact temperature derivative are retained.
"""
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _reduce_lme(COS, QOK, KOK, DIFF, A, MAX_LSE, DEN_S, COUNT,
                DS, PARTIAL, F, HK, P, I, J, START, LENGTH,
                T: tl.constexpr, C: tl.constexpr, TIME_MAJOR: tl.constexpr,
                FIRST: tl.constexpr, LAST: tl.constexpr, VJP: tl.constexpr):
    # Each program owns C adjacent receiver/source pairs within one (b,h,k).
    idx = tl.program_id(0)
    f = tl.program_id(1)
    pair = idx * C + tl.arange(0, C)
    t = tl.arange(0, T)
    in_range = pair < I * J
    real = (t[:, None] < LENGTH) & in_range[None, :]
    q_pos = ((f * P + START + t) * I)[:, None] + (pair // J)[None, :]
    k_pos = ((f * P + START + t) * J)[:, None] + (pair % J)[None, :]
    q_valid = tl.load(QOK + q_pos, real, other=0).to(tl.int1)
    k_valid = tl.load(KOK + k_pos, real, other=0).to(tl.int1)
    diff = tl.load(DIFF + pair, in_range, other=0).to(tl.int1)
    valid = q_valid & k_valid & diff[None, :]
    if TIME_MAJOR:
        row = t * F + f
    else:
        row = f * P + t
    pos = (row * (I * J))[:, None] + pair[None, :]
    cos = tl.load(COS + pos, real, other=0.0)
    a = tl.load(A + f % HK)
    out = f * I * J + pair
    if VJP:
        lse = tl.load(MAX_LSE + out, in_range, other=0.)
        s = tl.load(DEN_S + out, in_range, other=0.)
        ds = tl.load(DS + out, in_range, other=0.)
        logp = tl.where(valid, cos * a - lse[None, :], -float("inf"))
        dc = tl.exp(logp) * ds[None, :]
        # COS is a private, recomputed GEMM output. Every element has one owner.
        tl.store(COS + pos, dc, real)
        g = tl.sum(tl.sum(dc * (cos - s[None, :]), axis=0), axis=0)
        gpos = f * tl.num_programs(0) + idx
        if not FIRST:
            g += tl.load(PARTIAL + gpos)
        tl.store(PARTIAL + gpos, g)
    else:
        z = tl.where(valid, cos * a, -float("inf"))
        peak = tl.max(z, axis=0)
        n = tl.sum(valid.to(tl.int32), axis=0)
        if not FIRST:
            old_peak = tl.load(MAX_LSE + out, in_range, other=-float("inf"))
            old_den = tl.load(DEN_S + out, in_range, other=0.0)
            peak = tl.maximum(old_peak, peak)
            n += tl.load(COUNT + out, in_range, other=0)
        origin = tl.where(n > 0, peak, 0.)
        den = tl.sum(tl.exp(z - origin[None, :]), axis=0)
        if not FIRST:
            den += old_den * tl.exp(old_peak - origin)
        if LAST:
            lse = origin + tl.log(tl.maximum(den, 1.0))
            s = (lse - tl.log(tl.maximum(n, 1).to(tl.float32))) / a
            tl.store(MAX_LSE + out, lse, in_range)
            tl.store(DEN_S + out, s, in_range)
        else:
            tl.store(MAX_LSE + out, peak, in_range)
            tl.store(DEN_S + out, den, in_range)
        tl.store(COUNT + out, n, in_range)


def _run(q, k, qo, ko, ids, a, tile, lse, s, count, ds=None):
    b, h, slots, p, i, d = q.shape
    j = k.size(-2)
    f = b * h * slots
    tm = p > tile
    # With a single tile there is no repacking. Otherwise time-first layout
    # keeps every ragged sub-batch contiguous for BMM and its two adjoints.
    def pack(x):
        if tm:
            x = x.movedim(3, 0)
        return x.contiguous().view(f*p, x.size(-2), d)

    left, right = pack(q), pack(k)
    t = triton.next_power_of_2(min(p, tile))
    c = 32 if t >= 32 else 64
    grid = (triton.cdiv(i*j, c), f)
    vjp = ds is not None
    if vjp:
        dq, dk = torch.empty_like(left), torch.empty_like(right)
        partial = a.new_empty((b,h,slots,grid[0]))
        ds = ds.contiguous()
    else:
        # Dummy pointers in statically eliminated branches.
        partial = ds = a
    for start in range(0, p, tile):
        length = min(p-start, tile)
        span = slice(start*f, (start+length)*f)
        l, r = left[span], right[span]
        pairwise = torch.bmm(l, r.transpose(-1,-2))
        _reduce_lme[grid](pairwise, qo, ko, ids, a, lse, s, count,
                          ds, partial, f, h*slots, p, i, j, start, length,
                          t, c, tm, start == 0, start+length == p, vjp,
                          num_warps=4, enable_fp_fusion=False)
        if vjp:
            torch.bmm(pairwise, r, out=dq[span])
            torch.bmm(pairwise.transpose(-1,-2), l, out=dk[span])
        del pairwise
    if vjp:
        def unpack(x):
            if tm:
                return x.view(p,b,h,slots,x.size(-2),d).movedim(0,3)
            return x.view(b,h,slots,p,x.size(-2),d)
        return unpack(dq), unpack(dk), partial.sum((0,3)) / a


class UnitLMECuda(torch.autograd.Function):
    """CUDA FP32, time tiles of 1..128, first-order VJP only."""
    @staticmethod
    def forward(ctx, q, k, qok, kok, ids, a, tile):
        if not q.is_cuda or q.dtype != torch.float32 or k.dtype != q.dtype or a.dtype != q.dtype:
            raise TypeError("UnitLMECuda expects CUDA FP32 inputs")
        if not 1 <= tile <= 128 or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("UnitLMECuda requires 1..128 position tiles and TF32 disabled")
        b,h,slots,p,i,d = q.shape
        j = k.size(-2)
        if (tuple(k.shape) != (b,h,slots,p,j,d) or tuple(a.shape) != (h,slots)
                or qok.shape != q.shape[:-1] or kok.shape != k.shape[:-1]
                or tuple(ids.shape) != (i,j) or min(b,h,slots,p,i,j,d) < 1
                or any(x.device != q.device for x in (k,qok,kok,ids,a))):
            raise ValueError("incompatible UnitLMECuda inputs")
        qo,ko,ids,a = (x.contiguous() for x in (qok,kok,ids,a))
        s = q.new_empty((b,h,slots,i,j))
        lse = torch.empty_like(s)
        n = torch.empty_like(s, dtype=torch.int32)
        with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
            _run(q,k,qo,ko,ids,a,tile,lse,s,n)
        ctx.tile = tile
        ctx.mark_non_differentiable(n)
        ctx.save_for_backward(q,k,qo,ko,ids,a,lse,s)
        return s,n

    @staticmethod
    @once_differentiable
    def backward(ctx, ds, _):
        q,k,qo,ko,ids,a,lse,s = ctx.saved_tensors
        with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
            dq,dk,da = _run(q,k,qo,ko,ids,a,ctx.tile,lse,s,a,ds)
        return dq,dk,None,None,None,da,None
