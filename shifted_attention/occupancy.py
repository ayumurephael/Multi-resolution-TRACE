"""One native and one coarse proposal on a common physical support.

No clock/row remapping, interpolation, score stretching or full-file calibration
occurs here. The bounded logits and the occupancy gate are evaluated in fp64.
"""
import math
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from .raw_views import RATES, TILE, bounds, check


def install(net):
    cfg = net.config
    net.scale_meta = nn.Linear(4, cfg.stream_width, bias=False)
    net.occupancy_gate = nn.Linear(7, 1)
    nn.init.zeros_(net.scale_meta.weight)
    nn.init.zeros_(net.occupancy_gate.weight)
    nn.init.constant_(net.occupancy_gate.bias, cfg.occupancy_bias)
    if not cfg.scale_features:
        net.scale_meta.requires_grad_(False)
    if cfg.readout in ("constant", "fine"):
        net.occupancy_gate.weight.requires_grad_(False)
    if cfg.readout == "fine":
        net.occupancy_gate.bias.requires_grad_(False)


def parameters_for_pair(net):
    gate = net.occupancy_gate
    cfg = net.config
    return dict(theta=torch.cat((gate.bias, gate.weight.flatten())), readout=cfg.readout,
                scale_features=cfg.scale_features, steps=cfg.projection_steps, limit=cfg.logit_limit)


def bounded(raw, limit=12.):
    return limit * torch.tanh(raw / limit)


def jacobian_shift(u, m, valid, steps=40):
    """Constrained logit shift with a first-order implicit VJP, never unroll the solve."""
    u = torch.where(valid, u.double(), 0.)
    n = valid.sum(-1, keepdim=True)
    empty = n == 0
    m = torch.where(empty, 0.5, m.double())
    target = torch.logit(m)
    with torch.no_grad():
        lo = (target-u.masked_fill(~valid, -torch.inf).amax(-1, keepdim=True)).masked_fill(empty, 0.)
        hi = (target-u.masked_fill(~valid, torch.inf).amin(-1, keepdim=True)).masked_fill(empty, 0.)
        total = n*m
        for _ in range(steps):
            mid = .5*(lo+hi)
            left = ((u+mid).sigmoid()*valid).sum(-1, keepdim=True) < total
            lo = torch.where(left, mid, lo)
            hi = torch.where(left, hi, mid)
        root = .5*(lo+hi)
        z = u+root
        J = (z.sigmoid()*(-z).sigmoid()*valid).sum(-1, keepdim=True)
        # Keep the offending numerical inputs available for diagnosis. An
        # asynchronous device trap would destroy them before they can be saved.
        ok = empty | ((m > 0) & (m < 1) & J.isfinite() & (J > 0))
        if not bool(ok.all()):
            with tempfile.NamedTemporaryFile(prefix="mrtrace-projection-", suffix=".pt", delete=False) as f:
                torch.save(dict(u=u.detach().cpu(),m=m.detach().cpu(),valid=valid.cpu(),
                                jacobian=J.cpu(),steps=steps),f)
            raise FloatingPointError(f"Invalid target occupancy or Jacobian. Solver input saved at {f.name}")
    if torch.is_grad_enabled():
        err = n*m-((u+root).sigmoid()*valid).sum(-1, keepdim=True)
        root = root+(err-err.detach())/J.masked_fill(empty, 1.)
    return torch.where(valid, torch.where(n == 1, target, u+root), 0.)


def pair(raw1, rawd, rho, d, L, theta, valid, *, readout="conditional_projection",
         scale_features=True, steps=40, limit=12.):
    """raw1, valid [...,d]; rawd, rho and physical span L [...,1]; theta [8]."""
    if (d not in RATES[1:] or raw1.shape != valid.shape or valid.dtype != torch.bool or
            raw1.shape[-1] != d or rawd.shape != (*raw1.shape[:-1], 1) or
            rho.shape != rawd.shape or L.shape != rawd.shape or theta.shape != (8,)):
        raise ValueError("Misaligned occupancy inputs")
    n = valid.sum(-1, keepdim=True)
    u = bounded(raw1.double().masked_fill(~valid, 0.), limit)
    v = bounded(rawd.double().masked_fill(n == 0, 0.), limit)
    rho = rho.double().masked_fill(n == 0, 0.)
    L = L.double().masked_fill(n == 0, 0.)
    r, q = u.sigmoid(), v.sigmoid()
    a = (r*valid).sum(-1, keepdim=True)/n.clamp_min(1)
    spread = (r.masked_fill(~valid, 0.).amax(-1, keepdim=True)
              -r.masked_fill(~valid, 1.).amin(-1, keepdim=True)).masked_fill(n == 0, 0.)
    theta = theta.double()
    if readout == "fine":
        return u, u, v, a, torch.zeros_like(a)
    if readout == "constant":
        h = theta[:1].expand_as(q)
    else:
        context = (torch.full_like(a, math.log2(d)/5), L/65536, rho)
        if not scale_features:
            context = (torch.zeros_like(a),)*3
        f = torch.cat((*context, a, q, (q-a).abs(), spread), -1)
        h = theta[0]+(f*theta[1:]).sum(-1, keepdim=True)
    g = h.sigmoid()
    m = (1-g)*a+g*q
    if readout == "direct_mix":
        def logprob(x, y):
            return torch.logaddexp(F.logsigmoid(-h)+F.logsigmoid(x), F.logsigmoid(h)+F.logsigmoid(y))
        z = (logprob(u, v)-logprob(-u, -v)).masked_fill(~valid, 0.)
    elif readout in ("constant", "conditional_projection"):
        z = jacobian_shift(u, m, valid, steps)
    else:
        raise ValueError("Unknown occupancy readout")
    return z, u, v, m, g


def loss_pair(raw1, rawd, rho, d, L, theta, valid, Y, known, **options):
    """Augment point BCE with adjusted BCE and bin BCE weighted by known support."""
    z, u, v, _, _ = pair(raw1, rawd, rho, d, L, theta, valid, **options)
    mask = valid & known.bool()
    y = torch.where(mask, Y.double(), 0.)
    n = mask.sum(-1, keepdim=True)
    frac = y.sum(-1, keepdim=True)/n.clamp_min(1)

    def ce(x, target):
        return F.binary_cross_entropy_with_logits(x, target, reduction="none")
    total = ((ce(z, y)+ce(u, y))*mask).sum()+(ce(v, frac)*n).sum()
    return total/(3*mask.sum().clamp_min(1))


def as_tensor(x, device, dtype):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype, non_blocking=True)
    # Read-only mmap inputs are common. Do not expose writable aliases.
    if hasattr(x, "flags") and (not x.flags.writeable or any(i < 0 for i in x.strides)):
        x = x.copy()
    return torch.as_tensor(x, device=device, dtype=dtype)


def training_pair(net, values, Y, Y_known, d, k, *, packed=None):
    """One complete, uniformly sampled parent, one tile. Returns unscaled L_j.

    No cropping by label. Read just the two input windows and 512 target rows.
    """
    d, k = int(d), int(k)
    T, N = values.shape
    if d not in RATES[1:] or Y.shape != (T,) or Y_known.shape != (T,):
        raise ValueError("Expected a dense [T,N] parent with point labels and a coarse rate")
    device = next(net.parameters()).device

    def physical(rate):
        (a,b), (i,j) = bounds(T, rate, k)
        x = as_tensor(values[rate*a:min(rate*b,T)], device, torch.float64)[None]
        args = (x, torch.ones_like(x, dtype=torch.bool),
                torch.arange(x.shape[1], device=device, dtype=torch.float64)[None],
                torch.ones((1,N), device=device, dtype=torch.bool))
        return args, b-a, slice(i,j)

    def predict(args, **options):
        out = net(*args, tasks="tsad", view=options)
        check(out["anomaly_valid"].all(), "Invalid cell on a fully observed training parent")
        return out

    x, w, target = physical(1)
    y_grid, w_grid, cells = physical(d)
    if packed is None:
        packed = getattr(net, "packed_training_pairs", True)
    if packed and w == w_grid:
        result = predict(y_grid, rate=d, paired_native=x)
        native = result["anomaly_raw"][0,target]
    else:
        native = predict(x,rate=1)["anomaly_raw"][0,target]
        result = predict(y_grid,rate=d)
    coarse = result["anomaly_raw"][-1,cells]
    rho = result["rho"][-1,cells]
    span = result["span"][-1:]
    idx = slice(TILE*k, min(TILE*(k+1), T))
    pad = len(coarse)*d-len(native)
    blocks = lambda x: F.pad(x, (0,pad)).reshape(-1,d)
    valid = blocks(torch.ones_like(native, dtype=torch.bool))
    y = blocks(as_tensor(Y[idx], device, torch.float64))
    known = blocks(as_tensor(Y_known[idx], device, torch.bool))
    return loss_pair(blocks(native), coarse[:,None], rho[:,None], d, span.expand(len(coarse),1),
                     valid=valid, Y=y, known=known, **parameters_for_pair(net))
