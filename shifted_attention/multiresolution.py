"""Sensor-independent multiresolution operations. All clocks are relative FP64.
Clean windows use three views. Masked reconstruction never enters the pyramid.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .activation_policy import activation_policy
from .trace_normalization import masked_view, normalize

SCALES = (1, 8, 32)


def _groups(x, k, fill=0):
    return F.pad(x, (0, (-x.shape[-1]) % k), value=fill).unflatten(-1, (-1, k))


def statistics(x, seen, width):
    """Statistics of native, window-normalized rows [B,N,T], never pooled values."""
    v = _groups(torch.where(seen, x, 0.), width)
    mask = _groups(seen, width)
    count = mask.sum(-1)
    n = count.clamp_min(1).to(v.dtype)
    mean = v.sum(-1) / n
    var = (v - mean[..., None]).square().masked_fill(~mask, 0.).sum(-1) / n
    # Avoid a singular square-root derivative at constants for differentiable inputs.
    std = torch.where(var > 0, torch.where(var > 0, var, 1.).sqrt(), 0.)
    delta = v[..., 1:] - v[..., :-1]
    ok = mask[..., 1:] & mask[..., :-1]
    d1 = delta.abs().masked_fill(~ok, 0.).sum(-1) / ok.sum(-1).clamp_min(1)
    ok2 = ok[..., 1:] & ok[..., :-1]
    d2 = (delta[..., 1:] - delta[..., :-1]).abs().masked_fill(~ok2, 0.).sum(-1) / ok2.sum(-1).clamp_min(1)
    # One sort, five order statistics. Integer quarter coordinates avoid CPU transfers.
    sorted_x = v.masked_fill(~mask, torch.inf).sort(-1).values
    sorted_x = torch.where((count > 0)[..., None], sorted_x, 0.)
    last = (count - 1).clamp_min(0)
    idx4 = torch.stack([last, last * 2, last * 3], -1)
    lower = sorted_x.gather(-1, idx4 // 4)
    upper = sorted_x.gather(-1, (idx4 + 3) // 4)
    q1, med, q3 = (lower + (upper - lower) * ((idx4 % 4).to(v.dtype) * .25)).unbind(-1)
    maximum = sorted_x.gather(-1, last[..., None]).squeeze(-1)
    return torch.stack((mean, std, sorted_x[..., 0], maximum, d1, d2, med, q3-q1), -1)


def centers(clock, rows, width):
    time = _groups(torch.where(rows, clock, 0.), width)
    count = _groups(rows, width).sum(-1)
    return time.sum(-1) / count.clamp_min(1), count > 0


def safe_weights(z, ok, dim):
    z = z.masked_fill(~ok, -torch.inf)
    z = torch.where(ok.any(dim, keepdim=True), z, 0.)
    return z.softmax(dim).masked_fill(~ok, 0.)


def down(x, ok, kernel):
    """Masked depthwise stride=k correlation. [B,N,L,D], [B,N,L], [k,D or 1]."""
    k = kernel.shape[0]
    m = _groups(ok, k)
    val = F.pad(x.masked_fill(~ok[..., None], 0.), (0,0,0,(-x.size(-2)) % k))
    val = val.unflatten(-2, (-1,k))
    weights = safe_weights(kernel, m[..., None], -2)
    return (weights * val).sum(-2), m.any(-1)


def brackets(src, rows, dst):
    """One plan per batch, independent of sensors. Ignore padded grid centers."""
    last = (rows.sum(1, keepdim=True) - 1).clamp_min(0)
    hi = torch.searchsorted(src.masked_fill(~rows, torch.inf).contiguous(), dst.contiguous()).minimum(last)
    end = src.gather(1, hi)
    lo = torch.where(end <= dst, hi, (hi - 1).clamp_min(0))
    start = src.gather(1, lo)
    frac = (dst - start) / torch.where(lo == hi, 1., end - start)
    return lo, hi, torch.where(lo == hi, 0., frac.clamp(0., 1.))


def up(x, ok, plan):
    """Only geometrically adjacent centers with positive interpolation mass contribute."""
    lo, hi, frac = plan
    # Explicit gather keeps sensor and batch axes separate, even for B > 1.
    left = lo[:,None].expand(-1, x.shape[1], -1)
    right = hi[:,None].expand_as(left)
    a = (1. - frac[:,None]) * ok.gather(2, left)
    b = frac[:,None] * ok.gather(2, right)
    valid = (a+b) > 0
    den = torch.where(valid, a+b, 1.)
    lval = x.gather(2, left[...,None].expand(-1,-1,-1,x.shape[-1]))
    rval = x.gather(2, right[...,None].expand(-1,-1,-1,x.shape[-1]))
    return (lval * (a/den).to(x.dtype)[...,None] + rval * (b/den).to(x.dtype)[...,None]), valid


def equivalent(z, valid):
    """Window API returns a logit, not a probability or an already softplussed score."""
    z = z.double() if z.dtype == torch.float64 else z.float()
    z = z.masked_fill(~valid, 0.)
    count = valid.sum(-1)
    live = count > 0
    n = count.clamp_min(1).to(z.dtype)
    u = F.softplus(z, threshold=36.)
    s = (u * valid / n[...,None]).sum(-1)
    log_u = torch.where(z < -30., z, F.softplus(z.clamp_min(-30.), threshold=36.).log())
    parts = log_u.masked_fill(~valid, -torch.inf)
    log_s = torch.logsumexp(torch.where(live[...,None], parts, 0.), -1) - n.log()
    small = log_s < -25.
    safe_s = torch.where(small, 1., s)
    star = torch.where(small, log_s, s + (-torch.expm1(-safe_s)).log())
    star = torch.where(count == 1, z.sum(-1), star)
    return torch.where(live, star, 0.), live


class StreamGate(nn.Module):
    def __init__(self, scales, target, width):
        super().__init__()
        self.scales, self.target = scales, target
        self.proj = nn.ModuleDict()
        self.kernels = nn.ParameterDict()
        for s in scales:
            if s == target:
                continue
            self.proj[str(s)] = nn.Linear(width,width,bias=False)
            nn.init.eye_(self.proj[str(s)].weight)
            if s < target:
                self.kernels[str(s)] = nn.Parameter(torch.zeros(target//s,width))
        m = len(scales)
        self.gate = nn.Sequential(nn.Linear(m*width,64),nn.GELU(),nn.Linear(64,m))
        nn.init.xavier_uniform_(self.gate[0].weight)
        nn.init.zeros_(self.gate[0].bias)
        nn.init.zeros_(self.gate[2].weight)
        nn.init.zeros_(self.gate[2].bias)
        with torch.no_grad():
            self.gate[2].bias[scales.index(target)] = math.log(3*(m-1))

    def forward(self, sources, masks, plans):
        vals, available = [], []
        d = self.target
        for s,x in zip(self.scales,sources):
            ok = masks[s]
            if s < d:
                x, ok = down(x,ok,self.kernels[str(s)])
            elif s > d:
                x, ok = up(x,ok,plans[s,d])
            if s != d:
                x = self.proj[str(s)](x)
            ok = ok & masks[d]
            vals.append(x.masked_fill(~ok[...,None],0.))
            available.append(ok)
        logits = self.gate(torch.cat(vals,-1))
        return vals, torch.stack(available,-1), logits


class Fusion(nn.Module):
    def __init__(self, width, mode, *, fine_only=False):
        super().__init__()
        self.raw = nn.ParameterDict({str(d):nn.Parameter(torch.zeros(d,1)) for d in SCALES[1:]})
        self.mode = mode
        self.fine_only = fine_only
        self.layers = nn.ModuleList()
        if mode != "none":
            for stage, ds in enumerate((SCALES[:2], SCALES)):
                # Keep the 8x target in the first snapshot. The second snapshot
                # needs all three *sources*, but only the native target for v2.
                targets = (1,) if fine_only and stage == 1 else ds
                self.layers.append(nn.ModuleDict({
                    str(d):nn.ModuleList(StreamGate(ds,d,width) for _ in range(2)) for d in targets
                }))

    def _fuse(self, gates, masks, plans, *features):
        halves = [x.chunk(2,-1) for x in features]
        pairs = [gate([x[b] for x in halves],masks,plans) for b,gate in enumerate(gates)]
        dtype = torch.float64 if features[0].dtype == torch.float64 else torch.float32
        common = None
        if self.mode == 'common':
            common = .5*(pairs[0][2].to(dtype)+pairs[1][2].to(dtype))
        result = []
        for vals, ok, g in pairs:
            alpha = safe_weights(g.to(dtype) if common is None else common,ok,-1)
            result.append(sum(v * a[...,None] for v,a in zip(vals,alpha.unbind(-1))))
        return torch.cat(result,-1)

    def forward(self, features, masks, clocks, rows, run, remat, root_only):
        if self.mode == "none":
            return features
        edges = ((8,1),(32,1)) if self.fine_only or root_only else ((8,1),(32,1),(32,8))
        plans = {(s,d):brackets(clocks[s],rows[s],clocks[d]) for s,d in edges}
        for stage, layer in enumerate(self.layers):
            updated = {} if self.fine_only and stage == 1 else dict(features)
            for key,gates in layer.items():
                if root_only and stage == 1 and key != '1':
                    continue
                inputs = [features[s] for s in gates[0].scales]
                updated[int(key)] = run(self._fuse,gates,masks,plans,*inputs,rematerialize=remat)
            features = updated
        return features

class ExtraDecoder(nn.Module):
    """Independent copies, with no registration of the localization machinery."""
    def __init__(self, fine):
        super().__init__()
        self.config = fine.config
        self.adaptive_execution = fine.adaptive_execution
        for name in ("unpatch", "point_pool", "point_compress", "point_score"):
            setattr(self, name, copy.deepcopy(getattr(fine, name)))

    def forward(self,h,obs,remat):
        from .model import SRSAACER
        def decode(x,m):
            return SRSAACER._point_evidence_chunk(self,x,m,need_rca=False)[0]
        b,n,p,_ = h.shape
        width = self.config.patch_width
        step = min(self.config.patch_chunk_size, max(1,8192//(b*n*width)))
        return torch.cat([
            SRSAACER._run(self,decode,h[:,:,i:i+step],obs[:,:,i*width:(i+step)*width],
                          rematerialize=remat)
            for i in range(0,p,step)
        ],1)


def prepare(values,observed,time,channels,rows):
    if values.ndim!=3 or min(values.shape)<1 or values.shape!=observed.shape:
        raise ValueError("Expected nonempty values, observed [B,T,N]")
    b,t,n = values.shape
    if time.shape!=(b,t) or channels.shape!=(b,n):
        raise ValueError("time or channel mask shape mismatch")
    if rows is None:
        rows = torch.ones_like(time,dtype=torch.bool)
    if rows.shape != (b,t):
        raise ValueError("Expected rows [B,T]")
    rows = rows.bool()
    seen = observed.bool() & channels.bool()[:,None,:] & rows[:,:,None]
    dtype = torch.float64 if values.dtype==torch.float64 else torch.float32
    x = torch.where(seen,values,0.).to(dtype).transpose(1,2)
    clock = time.double()
    clock = torch.where(rows,clock-clock[:,:1],0.)
    bad = ((rows[:,1:] & (~rows[:,:-1] | (clock[:,1:]<=clock[:,:-1]))).any()
           | (~torch.isfinite(clock)).any() | (~torch.isfinite(x)).any())
    if x.is_cuda:
        torch._assert_async(~bad, "Invalid rows, timestamps or measurements")
    elif bad:
        raise ValueError("Expected prefix row masks, finite increasing clocks and finite observations")
    return x,seen.transpose(1,2),clock,rows


def tokenize_at(net,x,seen,clock,rows,d):
    from .model import patch_positions
    w = net.config.patch_width
    if d == 1:
        v,m,t,rm = x,seen,clock,rows
    else:
        pooled,m = down(x[...,None],seen,net.atf.raw[str(d)])
        v = pooled.squeeze(-1)
        t,rm = centers(clock,rows,d)
    pad = (-v.shape[-1]) % w
    obs = F.pad(m,(0,pad))
    flags = obs.unflatten(-1,(-1,w))
    valid = flags.any(-1)
    rp = F.pad(rm,(0,pad))
    row_bits = rp.unflatten(-1,(-1,w))[:,None].expand_as(flags)
    stats = statistics(x,seen,w*d)
    u = torch.cat((_groups(v,w),flags.to(v.dtype),row_bits.to(v.dtype),stats),-1)
    feats = net.tokenizer(u)
    pos = patch_positions(F.pad(t,(0,pad)),rp,w,feats.shape[-1])
    tokens = (feats + pos[:,None].to(feats.dtype)).masked_fill(~valid[...,None],0.)
    return tokens,valid,obs,pos,t,rm


def forward(net,values,observed,time,channel_valid,row_valid,reconstruction_mask,
            reconstruction_only,tasks,*,root_span=None):
    if tasks not in ("both","rca","tsad"):
        raise ValueError("Unknown tasks")
    if tasks != "tsad" and not hasattr(net, "acer_q"):
        raise ValueError("TSAD-only release does not contain a localizer")
    if reconstruction_only and reconstruction_mask is None:
        raise ValueError("Missing reconstruction mask")
    if reconstruction_mask is not None and not net.config.aux_reconstruction:
        raise ValueError("Reconstruction unavailable on export")
    x,seen,clock,rows = prepare(values,observed,time,channel_valid,row_valid)
    robust = net.atf.fine_only
    if robust and root_span is not None:
        raise ValueError("TRACE uses full-window RCA and does not restrict receiving patches")
    out = {}
    if not reconstruction_only:
        clean = normalize(x, seen, dtype=net.tokenizer.skip.weight.dtype) if robust else x
        native = tokenize_at(net,clean,seen,clock,rows,1)
        masks,obs,features,clocks,valid_clocks,points = {},{},{},{},{},{}
        for d in SCALES:
            tok,m,obs[d],_,t,rm = native if d==1 else tokenize_at(net,clean,seen,clock,rows,d)
            masks[d] = m
            if not net.atf.fine_only:
                points[d] = (t,rm)
            clocks[d],valid_clocks[d] = centers(clock,rows,d*net.config.patch_width)
            features[d] = net.encode(tok,m,m)
        remat = activation_policy(net.config,*masks[1].shape,net.activation_extra_gib).decoder
        enhanced = net.atf(features,masks,clocks,valid_clocks,net._run,remat,tasks=="rca")
        fine,E = net.point_evidence(enhanced[1],obs[1],remat,need_tsad=tasks!="rca",
                                    need_rca=tasks!="tsad")
        if root_span is not None:
            # Keep all evidence and all receivers through ATF. Restrict only ACER queries.
            return {"root_rounds": net.local_root_rounds(enhanced[1], E, masks[1], *root_span),
                    "patch_valid": masks[1]}
        if tasks != "tsad":
            out.update(net.root_from_evidence(enhanced[1], E, masks[1], remat,
                                              return_readout=True))
        if tasks != "rca" and net.atf.fine_only:
            # Keep the raw fine logit. Only the external full-file scorer applies
            # Softplus, after overlapping-window averaging and interpolation.
            out["anomaly_logits"] = fine[:, :values.shape[1]]
            out["anomaly_valid"] = seen.any(1)
        elif tasks != "rca":
            native_ok = seen.any(1)
            logits, supports = [fine[:,:values.shape[1]]], [native_ok]
            for d in SCALES[1:]:
                coarse_remat = activation_policy(net.config,*masks[d].shape,net.activation_extra_gib).decoder
                score = net.coarse[str(d)](enhanced[d],obs[d],coarse_remat)
                n = points[d][0].shape[1]
                plan = brackets(*points[d],clock)
                aligned,ok = up(score[:,None,:n,None],obs[d].any(1)[:,None,:n],plan)
                logits.append(aligned[:,0,:,0])
                supports.append(native_ok & ok[:,0])
            out["anomaly_logits"],out["anomaly_valid"] = equivalent(
                torch.stack(logits,-1),torch.stack(supports,-1))
    if reconstruction_mask is not None:
        if robust:
            # Keep selected patches as queries. Their complete embedding is
            # replaced by _reconstruction_sum before attention. No clean stats.
            masked,target,obs_pad = masked_view(x,seen,reconstruction_mask,net.config.patch_width,
                                                dtype=net.tokenizer.skip.weight.dtype)
            tok,m,_,pos,_,_ = tokenize_at(net,masked,seen,clock,rows,1)
        else:
            if reconstruction_only:
                native = tokenize_at(net,x,seen,clock,rows,1)
            tok,m,obs_pad,pos,_,_ = native
            target = values
        out["reconstruction_sse"] = net._reconstruction_sum(tok,m,reconstruction_mask,target,
                                                           obs_pad,time,row_valid,pos)
    return out
