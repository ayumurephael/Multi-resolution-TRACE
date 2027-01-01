"""Hopper reduction of patchwise squared key similarities."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _square_sum(C, Output, N, P, BN:tl.constexpr, BP:tl.constexpr):
    i = tl.program_id(0) * BN + tl.arange(0,BN)
    b = tl.program_id(1)
    t = tl.arange(0,BP)
    loc = b*P*N + t[:,None]*N + i[None,:]
    valid = (t[:,None] < P) & (i[None,:] < N)
    x = tl.load(C + loc, valid, other=0.)
    tl.store(Output + b*N + i, tl.sum(x*x,axis=0), i<N)


class PatchSquareCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx,key,tile):
        b,h,s,p,n,d=key.shape
        f=b*h*s
        # Chunk contiguous (batch,head,slot) groups, not time: the BMM
        # operand and the adjoint output are both views of existing storage.
        k=key.view(f,p,n,d)
        ctx.tile=tile
        ctx.save_for_backward(key)
        out=k.new_empty((f,n,n))
        bp=triton.next_power_of_2(p)
        bn=32 if bp>=64 else 64
        # The reduction reads each dot once, without spilling its square.
        for st in range(0,f,tile):
            left=k[st:st+tile].view(-1,n,d)
            cos=torch.bmm(left,left.transpose(1,2))
            _square_sum[(triton.cdiv(n*n,bn), min(f-st,tile))](
                      cos,out[st:st+tile],n*n,p,bn,bp,num_warps=4 if bp<=256 else 8)
            del cos
        return (.5*(out+out.mT)).view(b,h,s,n,n)

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        (key,)=ctx.saved_tensors
        b,h,s,p,n,d=key.shape
        tile=ctx.tile
        f=b*h*s
        k=key.view(f,p,n,d)
        dk=torch.empty_like(k)
        with torch.autocast("cuda",enabled=False):
            sym=(grad+grad.mT).mul_(2.).reshape(f,1,n,n)
            for st in range(0,f,tile):
                left=k[st:st+tile].view(-1,n,d)
                cos=torch.bmm(left,left.transpose(1,2))
                cos.view(-1,p,n,n).mul_(sym[st:st+tile])
                torch.bmm(cos,left,out=dk[st:st+tile].view(-1,n,d))
                del cos
        return dk.view_as(key),None
