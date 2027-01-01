"""Dense, differentiable correctness oracle for small windows. Do not launch full-size training with it."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def unit(x, visible, eps=1e-6):
    n = x.norm(dim=-1)
    ok = visible & (n >= eps)
    return torch.where(ok[..., None], x / n.clamp_min(eps)[..., None], 0.), ok


def affinities(rq, rk, vis, alpha):
    # [B,H,K,N,P,E], [B,N,P], [H,K]
    q, qok = unit(rq, vis[:, None, None])
    k, kok = unit(rk, vis[:, None, None])
    same = torch.eye(q.shape[3], device=q.device, dtype=torch.bool)
    ok = (qok.unsqueeze(-2) & kok.unsqueeze(-3)) & ~same[..., None]
    count = ok.sum(-1)
    a = alpha[None, :, :, None, None]
    c = torch.einsum("bhkipe,bhkjpe->bhkijp", q, k)
    z = (c * a[..., None]).masked_fill(~ok, -torch.inf)
    z = torch.where((count > 0)[..., None], z, 0.)
    s = (torch.logsumexp(z, -1) - count.clamp_min(1).to(q.dtype).log()) / a
    kk = torch.einsum("bhkipe,bhkjpe->bhkijp", k, k)
    size = kok.sum(-1).clamp_min(1).to(k.dtype)
    g = kk.square().sum(-1) / (size[...,None] * size[...,None,:]).sqrt()
    return s.masked_fill(count == 0, 0.), g, count


def project(r, beta, gamma):
    """pi = beta * relu(r-mu) / gamma. Prefix selection is discrete, mu differentiates."""
    with torch.no_grad():
        live = beta > 0
        exceeds = (beta * r.relu()).sum(-1, keepdim=True) > gamma
        ordered, idx = r.masked_fill(~live, -torch.inf).sort(-1, descending=True)
        b = beta.gather(-1, idx)
        x = ordered.masked_fill(b == 0, 0.)
        denom = b.cumsum(-1)
        good = (b > 0) & (x * denom > (x*b).cumsum(-1) - gamma)
        ids = torch.arange(1, r.shape[-1]+1, device=r.device)
        end = (good * ids).amax(-1, keepdim=True)
        pos = (ids <= end).expand_as(idx)
        picked = torch.zeros_like(pos).scatter(-1, idx, pos)
        picked = torch.where(exceeds, picked, live & (r > 0))
    b = beta.masked_fill(~picked, 0.)
    denom = b.sum(-1, keepdim=True)
    safe = torch.where(denom > 0, denom, 1.)
    mu = torch.where(exceeds, ((b*r).sum(-1, keepdim=True)-gamma)/safe, 0.)
    x = (r-mu).relu().masked_fill(~picked, 0.)
    pi = beta*x / gamma
    null = torch.where(exceeds, 0., (1-pi.sum(-1, keepdim=True)).clamp_min(0.))
    return x, pi, null.squeeze(-1), mu


def solve(u, g, gamma, steps=3, eps=1e-6):
    beta = u / ((u @ g) + eps)
    x = torch.zeros_like(u)
    pi = x
    states = []
    for t in range(steps):
        r = x + u
        if t:
            r = r - gamma*(pi @ g)
        x, pi, null, _ = project(r, beta, gamma)
        states.append(pi)
    return pi, null, states


def trajectories(pi, null, vis, kv):
    # pi[B,H,K,I,J], kv[B,H,J,P,2E]. Do not broadcast an [I,J,P] edge tensor.
    b,h,k,i,j = pi.shape
    p = vis.size(-1)
    weight = pi.flatten(2,3)
    z = vis[:,None].to(pi.dtype)
    m = (weight @ z).reshape(b,h,k,i,p)
    vec = (kv * z[...,None]).flatten(-2)
    num = (weight @ vec).reshape(b,h,k,i,p,-1)
    den = null[...,None] + m + 1.e-6
    live = m > 0
    logg = torch.where(live, m, 1.).log() - den.log()
    logg = logg.masked_fill(~live, 0.)
    return ((num/den[...,None]).transpose(2,3), live.transpose(2,3), logg.transpose(2,3))


def attend(q, kv, live, logg, bias, radius=8):
    b,h,i,k,p,_ = kv.shape
    key, val = kv.flatten(3,4).chunk(2, dim=-1)
    t = torch.arange(p, device=q.device)
    lag = (t[:,None]-t.repeat(k)[None,:]).clamp(-radius, radius) + radius
    logits = q @ key.transpose(-1,-2) / math.sqrt(q.shape[-1]) + bias[:,lag][None,:,None]
    logits = logits + logg.flatten(3,4).unsqueeze(-2)
    allow = live.flatten(3,4).unsqueeze(-2)
    logits = logits.masked_fill(~allow, -torch.inf)
    logits = torch.where(allow.any(-1,keepdim=True), logits, 0.)
    return logits.softmax(-1).masked_fill(~allow,0.) @ val


class GainSRSA(nn.Module):
    """Same forward contract as the pinned SRSA. FP32 or FP64 reference outside autocast."""
    def __init__(self, width=256, heads=8, slots=2):
        super().__init__()
        self.h, self.k, self.e = heads, slots, width//heads
        assert width % heads == 0
        for name in ('route_q','route_k','q_proj','k_proj','v_proj','out_proj','gate_proj'):
            layer = nn.Linear(width*(2 if name == 'v_proj' else 1),
                              width*(slots if name.startswith('route') else 1), bias=False)
            nn.init.xavier_uniform_(layer.weight)
            setattr(self, name, layer)
        self.value_norm = nn.LayerNorm(width, bias=False)
        a = torch.linspace(.1,5.,heads*slots).view(heads,slots)
        self.theta = nn.Parameter(torch.expm1(a-.05).log())
        self.eta = nn.Parameter(torch.full_like(a,math.atanh(-.2)))
        self.xi = nn.Parameter(torch.full_like(a,math.log(math.expm1(1.-1.e-4))))
        self.lag_bias = nn.Parameter(torch.zeros(heads,17))

    def routes(self,z,vis):
        def pack(f):
            return f(z).unflatten(-1,(self.h,self.k,self.e)).permute(0,3,4,1,2,5)
        s,g,count = affinities(pack(self.route_q), pack(self.route_k), vis,
                               .05+F.softplus(self.theta))
        u = (s-self.eta.tanh()[None,:,:,None,None]).relu().masked_fill(count == 0,0.)
        pi, null, states = solve(u, g, (1.e-4+F.softplus(self.xi))[None,:,:,None,None])
        return pi, null, count, states

    def forward(self,z,c_prev,query_valid,source_visible,*,tile_remat=None):
        if z.size(1) == 1:
            zero = sum(p.flatten()[:0].sum() for p in self.parameters())
            return torch.zeros_like(z) + zero + z.flatten()[:0].sum() + c_prev.flatten()[:0].sum()
        def heads(x):
            return x.unflatten(-1,(self.h,self.e)).permute(0,3,1,2,4)
        pi, null, _, _ = self.routes(z,source_visible)
        q = heads(self.q_proj(z))
        key = heads(self.k_proj(z))
        val = heads(self.v_proj(torch.cat([z,self.value_norm(c_prev)],-1)))
        mixed, live, logg = trajectories(pi, null, source_visible, torch.cat((key,val),-1))
        y = attend(q,mixed,live,logg,self.lag_bias).permute(0,2,3,1,4).flatten(-2)
        dr = self.out_proj(y*self.gate_proj(z).sigmoid())
        return dr.masked_fill(~query_valid[...,None],0.)
