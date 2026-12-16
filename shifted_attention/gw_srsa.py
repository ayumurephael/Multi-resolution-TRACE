"""Gain-weighted anti-redundancy SRSA. All joint reductions keep heads and slots distinct."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import accumulation_dtype, masked_rows
from .gw_lag import read_mixture
from .gw_mm import solve_mm
from .srsa import SoftRoutedChannelAttention, _slices, _origin_and_exp


def _unit(x, visible, floor):
    norm = torch.linalg.vector_norm(x,dim=-1)
    valid = visible & (norm >= floor)
    unit = x/torch.where(valid,norm,1.).unsqueeze(-1)
    return masked_rows(unit,valid),valid


class _UnitLME(torch.autograd.Function):
    """Inputs [B,H,K,P,I,E], [B,H,K,P,J,E], head/slot-specific valid endpoints."""

    @staticmethod
    def forward(ctx,q,k,qok,kok,ids,a,tile):
        scale = a[None,:,:,None,None,None]
        maximum = None
        for t in _slices(q.size(3),tile):
            legal = qok[:,:,:,t,:,None] & kok[:,:,:,t,None,:] & ids
            score = q[:,:,:,t] @ k[:,:,:,t].transpose(-1,-2)
            peak, ex = _origin_and_exp(score*scale,legal,3)
            part = ex.sum(3,keepdim=True)
            num = legal.sum(dim=3,dtype=torch.int32)
            if maximum is None:
                maximum,total,count = peak,part,num
            else:
                new = torch.maximum(maximum,peak)
                origin = torch.where(torch.isfinite(new),new,0.)
                total = total*(maximum-origin).exp()+part*(peak-origin).exp()
                maximum,count = new,count+num
        lse = torch.where(count>0,maximum.squeeze(3),0.)+total.squeeze(3).clamp_min(1.).log()
        s = (lse-count.clamp_min(1).to(q.dtype).log())/a[None,:,:,None,None]
        ctx.save_for_backward(q,k,qok,kok,ids,a,lse,s)
        ctx.mark_non_differentiable(count)
        ctx.tile = tile
        return s,count

    @staticmethod
    def backward(ctx,ds,_):
        q,k,qo,ko,ids,a,lse,s=ctx.saved_tensors
        dq,dk,da=torch.empty_like(q),torch.empty_like(k),torch.zeros_like(a)
        with torch.autocast(q.device.type,enabled=False):
            for t in _slices(q.size(3),ctx.tile):
                left,right=q[:,:,:,t],k[:,:,:,t]
                legal=qo[:,:,:,t,:,None] & ko[:,:,:,t,None,:] & ids
                c=left @ right.transpose(-1,-2)
                dc=(c*a[None,:,:,None,None,None]-lse.unsqueeze(3)).masked_fill(~legal,-torch.inf).exp()
                dc=dc*ds.unsqueeze(3)
                da=da+(dc*(c-s.unsqueeze(3))).sum((0,3,4,5))/a
                dq[:,:,:,t]=dc @ right
                dk[:,:,:,t]=dc.transpose(-1,-2) @ left
        return dq,dk,None,None,None,da,None


def _join(parts,dim):
    return parts[0] if len(parts)==1 else torch.cat(parts,dim)


def affinities(rq,rk,visible,a,floor,tiles):
    """Stream LME along time; a single zero-padded key Gram per window/head/slot."""
    i_tile,j_tile,p_tile = tiles
    ids=torch.arange(visible.shape[1],device=visible.device)
    vis=visible.transpose(1,2)[:,None,None]
    q,qo=_unit(rq,vis,floor)
    k,ko=_unit(rk,vis,floor)
    trajectory=k.transpose(3,4).flatten(-2)
    norm=ko.sum(3,dtype=k.dtype).clamp_min(1.).rsqrt()
    # Apply normalization after the dot product to avoid a second large copy of K.
    c=(trajectory @ trajectory.transpose(-1,-2))*(norm.unsqueeze(-1)*norm.unsqueeze(-2))
    gram=(.5*(c+c.transpose(-1,-2))).square()
    reduce=_UnitLME.apply
    if (q.is_cuda and q.dtype==torch.float32 and p_tile<=128 and q.size(3)>=16
            and q.size(4)>=16 and torch.cuda.get_device_capability(q.device)[0]>=9
            and not torch.are_deterministic_algorithms_enabled()):
        from ._gw_lme_triton import UnitLMECuda
        reduce=UnitLMECuda.apply
    s_rows,n_rows=[],[]
    for i in _slices(len(ids),i_tile):
        scores,counts=[],[]
        for j in _slices(len(ids),j_tile):
            s,n=reduce(q[:,:,:,:,i],k[:,:,:,:,j],qo[:,:,:,:,i],ko[:,:,:,:,j],
                               ids[i,None]!=ids[None,j],a,p_tile)
            scores.append(s)
            counts.append(n)
        s_rows.append(_join(scores,-1))
        n_rows.append(_join(counts,-1))
    return _join(s_rows,-2),gram,_join(n_rows,-2)


class GainSRSA(SoftRoutedChannelAttention):
    def __init__(self,config,*,use_lag_vjp=False):
        super().__init__(config,use_lag_vjp=use_lag_vjp)
        self.eta=nn.Parameter(torch.full_like(self.theta,math.atanh(config.initial_threshold)))
        self.xi=nn.Parameter(torch.full_like(
            self.theta,math.log(math.expm1(config.initial_gamma-config.gamma_floor))))
        self.floor=config.min_norm
        self.gamma_floor=config.gamma_floor
        self.eps_mm=config.eps_mm
        self.lme_tiles=(config.lme_receivers,config.lme_sources,config.lme_positions)
        if self.merge_slots or self.slots != 2 or config.mm_steps != 3:
            raise ValueError("GW-SRSA requires two unmerged slots and three MM iterations")

    def _routes(self,z,visible,report=False):
        dtype=accumulation_dtype(z)
        rq,rk=self._route_inputs(z,None,None,dtype)
        with torch.autocast(z.device.type,enabled=False):
            tau=self.tau_min+F.softplus(self.theta.to(dtype))
            gamma=self.gamma_floor+F.softplus(self.xi.to(dtype))
            threshold=self.eta.to(dtype).tanh()
            s,g,count=affinities(rq,rk,visible,tau,self.floor,self.lme_tiles)
            ok=count>0
            u=F.relu(s-threshold[None,:,:,None,None]).masked_fill(~ok,0.)
            out=solve_mm(u,g,gamma[None,:,:,None,None],self.eps_mm,history=report)
            if not report:
                return out
            pi,null,states=out
            return dict(weights=pi,null=null,pair_valid=ok,common_visible_count=count,
                        candidate_count=ok.sum(-1),threshold=threshold,gamma=gamma,
                        temperature=tau,gain=u,score=s,gram=g,iterations=states)

    @torch.no_grad()
    def route_weights(self,z,source_visible):
        return self._routes(z,source_visible,True)

    def forward(self,z,c_prev,query_valid,source_visible,*,tile_remat=None):
        if z.ndim!=4 or z.shape!=c_prev.shape or z.shape[:3]!=query_valid.shape or source_visible.shape!=query_valid.shape:
            raise ValueError("Expected [B,N,P,C] streams and [B,N,P] masks")
        if query_valid.dtype!=torch.bool or source_visible.dtype!=torch.bool:
            raise TypeError("Boolean masks required")
        if z.size(1)==1:
            zero=sum(w.reshape(-1)[:0].sum() for w in self.parameters())
            return torch.zeros_like(z)+zero+z.flatten()[:0].sum()+c_prev.flatten()[:0].sum()
        if z.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("GW-SRSA needs IEEE fp32 route reductions; disable TF32 matmul")
        remat=self.remat if tile_remat is None else tile_remat
        pi,null=self._routes(z,source_visible)
        def heads(x):
            return x.unflatten(-1,(self.heads,self.head_dim)).permute(0,3,1,2,4)
        q=heads(self.q_proj(z))
        key=heads(self.k_proj(z))
        val=heads(self.v_proj(torch.cat((z,self.value_norm(c_prev)),dim=-1)))
        kv=torch.cat((key,val),dim=-1)
        values=[]
        for i in _slices(z.size(1),self.channel_tile):
            y=read_mixture(q[:,:,i],kv,pi[:,:,:,i],null[:,:,:,i],source_visible,self.lag_bias,
                           time_tile=self.time_tile,source_tile=self.source_tile,
                           use_lag_vjp=self.use_lag_vjp,remat=remat and self.training)
            values.append(y.permute(0,2,3,1,4).flatten(-2))
        return masked_rows(self.out_proj(_join(values,1)*self.gate_proj(z).sigmoid()),query_valid)
