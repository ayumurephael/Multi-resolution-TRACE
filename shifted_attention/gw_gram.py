"""Patchwise squared-cosine redundancy, shared by training and deployment.

For donor i the feature map concatenates vec(k_pi k_pi^T) / sqrt(n_i)
over patches p. Invalid unit keys have already been zeroed. Its Gram is
sum_p (k_pi^T k_pj)^2 / sqrt(n_i n_j). Pairwise overlap counts must NOT
replace the two donor counts: that quotient need not be positive semidefinite.
"""
from importlib.util import find_spec

import torch
from torch.autograd.function import once_differentiable

_HAS_TRITON = find_spec("triton") is not None


class _PatchSquareSum(torch.autograd.Function):
    """Reduce K K^T per patch and recompute it for the exact first-order VJP.

    Only K survives to backward, not a [B,H,K,P,N,N] tensor or an expanded
    outer-product feature. Workspaces are reused for squared dots and dC.
    """
    @staticmethod
    def forward(ctx, key, tile):
        b,h,slots,p,n,d = key.shape
        ctx.tile = tile
        ctx.save_for_backward(key)
        total = None
        for start in range(0, p, tile):
            k = key[..., start:start+tile, :, :].reshape(-1,n,d)
            cos = torch.bmm(k, k.transpose(1,2))
            part = cos.square_().view(b,h,slots,-1,n,n).sum(3)
            total = part if total is None else total.add_(part)
            del cos, k
        # Defend the symmetry required by the QP against GEMM round-off.
        return (total + total.transpose(-1,-2)) * .5

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (key,) = ctx.saved_tensors
        b,h,slots,p,n,d = key.shape
        # For C = K K^T, dK = 2 ((dG + dG^T) * C) K. The norm factors
        # have already been applied to grad by the outer multiplication.
        with torch.autocast(key.device.type, enabled=False):
            both = (grad + grad.transpose(-1,-2)).mul_(2.).unsqueeze(3)
            dk = torch.empty_like(key, memory_format=torch.contiguous_format)
            for start in range(0, p, ctx.tile):
                sl = slice(start, start+ctx.tile)
                k = key[..., sl, :, :].reshape(-1,n,d)
                cos = torch.bmm(k, k.transpose(1,2))
                cos.view(b,h,slots,-1,n,n).mul_(both)
                if ctx.tile >= p:
                    torch.bmm(cos, k, out=dk.view(-1,n,d))
                else:
                    dk[..., sl, :, :] = torch.bmm(cos, k).view(b,h,slots,-1,n,d)
                del cos, k
        return dk, None


def patch_gram(k, ko, p_tile):
    """k[B,H,K,P,N,E] normalized by _unit; ko is its boolean endpoint mask.

    Counts are per donor, head and slot. The denominator is one for a
    completely absent donor, whose feature and entire Gram row are zero.
    """
    b,h,slots,p,n,_ = k.shape
    # Cap the transient pairwise work buffer at 128 MiB (or one patch).
    budget = (128 << 20) // (b*h*slots*n*n*k.element_size())
    tile = max(1, min(p, p_tile, budget))
    with torch.autocast(k.device.type, enabled=False):
        scale = ko.sum(3, dtype=k.dtype).clamp_min(1.).rsqrt()
        if (_HAS_TRITON and k.is_cuda and k.dtype == torch.float32 and k.is_contiguous()
                and 128 < p <= 1024 and n <= 128 and torch.cuda.get_device_capability(k.device)[0] >= 9
                and not torch.are_deterministic_algorithms_enabled()):
            # Long windows: preserve full time runs in the BMM operand, then
            # fuse the square and time reduction into one Triton kernel.
            from ._gw_gram_triton import PatchSquareCuda
            groups = max(1, (128 << 20) // (p*n*n*k.element_size()))
            with torch.cuda.device(k.device):
                gram = PatchSquareCuda.apply(k, groups)
        else:
            gram = _PatchSquareSum.apply(k, tile)
        return gram * (scale.unsqueeze(-1)*scale.unsqueeze(-2))
