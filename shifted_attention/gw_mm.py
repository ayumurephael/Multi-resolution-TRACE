"""Three differentiable gain-weighted MM updates. Last dimension = donors.

Every projection is exact up to roundoff. Three projections do not in
general solve the original QP. Reconsider *all* positive gains every round.
"""
import torch


def project(r, beta, gamma):
    """Torch reference with centered prefix sums, fp64 breakpoints and live dual."""
    work = r.double()
    b = beta.double()
    g = gamma.double()
    # Freeze only discrete choices; reconstruct mu in original order below.
    with torch.no_grad():
        active = beta > 0
        pos = work.clamp_min(0).masked_fill(~active, 0.)
        binding = (pos*b).sum(-1,keepdim=True) > g
        sorted_r, order = pos.sort(dim=-1,descending=True)
        weights = b.gather(-1,order)
        shift = sorted_r[..., :1]
        delta = sorted_r - shift
        cumul = weights.cumsum(-1)
        keep = (sorted_r>0) & (delta*cumul > (weights*delta).cumsum(-1)-g)
        support = torch.zeros_like(keep).scatter(-1,order,keep)
        support = torch.where(binding,support,pos>0)
    chosen = torch.where(support,b,0.)
    den = chosen.sum(-1,keepdim=True)
    delta = work - shift
    mu = ((chosen*delta).sum(-1,keepdim=True)-g)/torch.where(den>0,den,1.)
    x = torch.where(support,torch.where(binding,delta-mu,work).relu(),0.)
    pi = b*x/g
    null = torch.where(binding,0.,(1.-pi.sum(-1,keepdim=True)).clamp_min(0.))
    return x.to(r.dtype),pi.to(r.dtype),null.to(r.dtype).squeeze(-1)


def solve_mm(u, gram, gamma, eps=1e-6, *, accelerated=True, history=False):
    """u [B,H,K,I,N], shared Gram [B,H,K,N,N], gamma [1,H,K,1,1]."""
    fn = project
    if (accelerated and u.is_cuda and u.dtype == torch.float32 and u.ndim == 5
            and u.size(-1) <= 128 and not torch.are_deterministic_algorithms_enabled()):
        from ._gw_mm_triton import project_cuda
        fn = project_cuda
    beta = u / ((u @ gram) + eps)
    x,pi,null = fn(u,beta,gamma)
    states = [pi] if history else None
    for _ in range(2):
        r = (x+u) - gamma*(pi @ gram)
        x,pi,null = fn(r,beta,gamma)
        if history:
            states.append(pi)
    if history:
        return pi,null,states
    return pi,null


def certify_row(s, gram, gamma, pi, reference=None):
    """Numerical bracket on suboptimality for one legal row, including signed gains.

    An invalid or absent external minimizer cannot invalidate the tangent at pi.
    Call on detached tensors for diagnostics, never as a training regularizer.
    """
    s,G,p = s.double(),gram.double(),pi.double()
    def feasible(v):
        v=v.clamp_min(0.)
        return v/v.sum().clamp_min(1.)
    def tangent(v):
        d=gamma*(G @ v)-s
        val=.5*((d-s)@v)
        return val, val-v@d+d.min().clamp_max(0.)
    if not p.numel():
        return 0.,0.,0.
    q=feasible(p)
    val,low=tangent(q)
    hi=val
    if reference is not None and torch.isfinite(reference).all():
        obj,lb=tangent(feasible(reference.double()))
        hi,low=torch.minimum(hi,obj),torch.maximum(low,lb)
    return float(val-hi),float((val-low).clamp_min(0)),float((q-p).abs().max())
