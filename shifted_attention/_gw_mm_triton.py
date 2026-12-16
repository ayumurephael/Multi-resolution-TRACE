"""Exact rowwise weighted projections and analytic VJP on CUDA.

Sort positive breakpoints and carry the original lane in the low bits.
The largest width dispatched here is 128. Inputs/outputs are fp32; double
precision row reductions avoid expensive device synchronization for retries.
"""
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _project(R,B,G,X,PI,NU,BIND, rows, I, HK, N:tl.constexpr, W:tl.constexpr, M:tl.constexpr):
        row = tl.program_id(0)*M + tl.arange(0,M)
        col = tl.arange(0,W)
        idx = row[:,None]*N + col[None,:]
        ok = (row[:,None] < rows) & (col[None,:] < N)
        r = tl.load(R+idx,ok,0.)
        b = tl.load(B+idx,ok,0.)
        g = tl.load(G+(row//I)%HK).to(tl.float64)
        pos = tl.where((r>0.) & (b>0.), r, 0.)
        bits = pos.to(tl.int32,bitcast=True).to(tl.int64)
        packed = (bits << 8) | col[None,:].to(tl.int64)
        ordered = tl.sort(packed,dim=1,descending=True)
        perm = (ordered & 255).to(tl.int32)
        vals = (ordered >> 8).to(tl.int32).to(tl.float32,bitcast=True).to(tl.float64)
        sb = tl.gather(b,perm,axis=1).to(tl.float64)
        # Transform by the row maximum to retain small binding budgets.
        center = tl.max(pos,1).to(tl.float64)
        delta = vals - center[:,None]
        prefix = tl.cumsum(sb,axis=1)
        weighted = tl.cumsum(sb * delta,axis=1)
        pick = (vals>0.) & (delta*prefix > weighted-g[:,None])
        coeff = tl.where(pick,sb,0.)
        total = tl.sum(coeff,1)
        mu0 = (tl.sum(coeff*delta,1)-g)/tl.where(total>0.,total,1.)
        mass = tl.sum(b.to(tl.float64)*pos.to(tl.float64),1)
        binding = mass > g
        x = tl.where(binding[:,None],(pos.to(tl.float64)-center[:,None])-mu0[:,None],
                     pos.to(tl.float64))
        x = tl.where(pos>0.,tl.maximum(x,0.),0.)
        p = b.to(tl.float64)*x/g[:,None]
        tl.store(X+idx,x,ok)
        tl.store(PI+idx,p,ok)
        tl.store(NU+row,tl.where(binding,0.,tl.maximum(1.-mass/g,0.)),row<rows)
        tl.store(BIND+row,binding,row<rows)

    @triton.jit
    def _vjp(X,B,G,BIND,DX,DP,DN,DR,DB,DG,rows,I,HK,N:tl.constexpr,W:tl.constexpr,M:tl.constexpr):
        row = tl.program_id(0)*M + tl.arange(0,M)
        col = tl.arange(0,W)
        idx = row[:,None]*N + col[None,:]
        ok = (row[:,None]<rows) & (col[None,:]<N)
        x = tl.load(X+idx,ok,0.).to(tl.float64)
        beta = tl.load(B+idx,ok,0.).to(tl.float64)
        g = tl.load(G+(row//I)%HK).to(tl.float64)
        binding = tl.load(BIND+row,row<rows,0).to(tl.int1)
        dx = tl.load(DX+idx,ok,0.).to(tl.float64)
        dp = tl.load(DP+idx,ok,0.).to(tl.float64)
        dn = tl.load(DN+row,row<rows,0.).to(tl.float64)
        dp = dp - tl.where(binding,0.,dn)[:,None]
        z = dp/g[:,None]
        b = tl.where(x>0.,beta,0.)
        a = tl.where(x>0.,dx+z*b,0.)
        den = tl.sum(b,1)
        correction = tl.where(binding,tl.sum(a,1)/tl.where(den>0.,den,1.),0.)
        tl.store(DR+idx,a-b*correction[:,None],ok)
        tl.store(DB+idx,x*(z-correction[:,None]),ok)
        tl.store(DG+row,correction-tl.sum(z*b*x,1)/g,row<rows)


def _layout(r):
    n = r.size(-1)
    w = triton.next_power_of_2(n)
    m = 256//w
    rows = r.numel()//n
    return (triton.cdiv(rows,m),), (rows,r.size(3),r.size(1)*r.size(2),n,w,m)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,r,b,g):
        grid,args = _layout(r)
        x,p = torch.empty_like(r),torch.empty_like(r)
        null = r.new_empty(r.shape[:-1])
        bind = torch.empty_like(null,dtype=torch.bool)
        _project[grid](r,b,g,x,p,null,bind,*args,num_warps=4)
        ctx.save_for_backward(x,b,g,bind)
        return x,p,null

    @staticmethod
    def backward(ctx,dx,dp,dn):
        x,b,g,bind = ctx.saved_tensors
        grid,args = _layout(x)
        dr,db,dg = torch.empty_like(x),torch.empty_like(b),x.new_empty(x.shape[:-1])
        _vjp[grid](x,b,g,bind,dx.contiguous(),dp.contiguous(),dn.contiguous(),dr,db,dg,*args,num_warps=4)
        return dr,db,dg.sum((0,3)).view_as(g)


def project_cuda(r,b,g):
    if triton is None or not hasattr(tl,"gather") or r.size(-1)<2:
        from .gw_mm import project
        return project(r,b,g)
    return _Projection.apply(r.contiguous(),b.contiguous(),g.contiguous())
