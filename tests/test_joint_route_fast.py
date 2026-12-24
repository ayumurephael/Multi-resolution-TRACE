"""CUDA VJP acceptance and timing. Run with -s to print median GPU milliseconds."""
import statistics

import pytest
import torch

from shifted_attention.gw_srsa import redistribute


def sample(n, p, device, dtype, b=2, heads=2):
    torch.manual_seed(1731 + n + p)
    vis = torch.ones(b, n, p, device=device, dtype=torch.bool)
    if b > 1:
        vis[1] = torch.rand((n, p), device=device) > .4
        vis[1, -1] = False
    ko = vis.transpose(1,2)[:,None,None].expand(-1, heads, 2, -1, -1).contiguous()
    ko[0, 0, 0, :, 0] = False
    k = torch.randn(*ko.shape, 32, device=device, dtype=dtype)
    k[..., 1, :] = k[..., :1, 1, :].clone()  # constant source
    # Threshold-neighbouring sources exercise the exact energy decision.
    for i, eps in ((2, .00999), (3, .01001)):
        k[..., i, :] = 0.
        k[..., i, 0] = 1.
        k[..., i, 1] = torch.arange(p, device=device).remainder(2)*2*eps-eps
    k = torch.nn.functional.normalize(k, dim=-1) * ko[..., None]
    count = (vis[:, None, None].to(dtype) @ ko.to(dtype)).int()
    count.diagonal(dim1=-2,dim2=-1).zero_()
    score = (torch.rand(count.shape, device=device, dtype=dtype) * 2 - 1.).masked_fill(count == 0, 0.)
    prob = torch.rand_like(score)
    prob[..., 0, :] = 0.
    prob = prob.masked_fill((count == 0) | (prob < .1), 0.)
    prob = .8 * prob / prob.sum(-1,keepdim=True).clamp_min(1.)
    for x in (score, prob, k):
        x.requires_grad_()
    return score, prob, k, ko, count, vis


def analytical_reference(args, dy):
    """Tensor form of the custom VJP, separate from autograd through the full operator."""
    s, pi, k, ko, count, vis = args
    _, info = redistribute(*args, report=True)
    r = info["pair_residual"]
    d = r.abs().amax((-2,-1), keepdim=True).clamp_min(1)
    size = ko.sum(3).clamp_min(1).to(k.dtype)
    v = (k - (k.sum(3)/size[..., None]).unsqueeze(3)).masked_fill(~ko.unsqueeze(-1),0.)
    energy = lambda x: x.square().sum((3,5))
    keep = energy(v) >= 1e-4 * energy(k)
    t = torch.where(keep[...,None,:,None], v, k).transpose(3,4).flatten(-2)
    squared = t.square().sum(-1)
    inv = torch.where(squared > 0, squared, 1.).rsqrt()
    scale = inv[..., :, None] * inv[..., None, :]
    c = (t @ t.mT)*scale
    c = .5 * (c + c.mT)
    gram = c.square()
    expo = (r/d - pi @ gram).exp()
    z = pi * expo
    den = z.sum(-1,keepdim=True)
    den = torch.where(den > 0, den, 1.)
    dm = (dy*z).sum(-1,keepdim=True)/den
    dz = (dy-dm) * (pi.sum(-1,keepdim=True)/den)
    dh = dz*z
    dpi = dm + dz*expo - dh @ gram.mT
    dg = -pi.mT @ dh
    dc = 2 * (dg+dg.mT) * c
    radial = (dc*c).sum(-1)*inv*inv
    dw = ((dc*scale) @ t) - radial[..., None]*t
    dw = dw.unflatten(-1, (k.size(3), k.size(-1))).transpose(3,4)
    masked = dw.masked_fill(~ko.unsqueeze(-1), 0.)
    dk = torch.where(keep[..., None, :, None],
                     masked - (masked.sum(3)/size[..., None]).unsqueeze(3), dw)
    ties = (r.abs() == d)
    correction = (dh*r).sum((-1,-2),keepdim=True) / (d * ties.sum((-1,-2),keepdim=True).clamp_min(1))
    dr = (dh - r.sign()*ties*correction)/d
    ds = redistribute(dr, pi, k, ko, count, vis, report=True)[1]["pair_residual"]
    return ds, dpi, dk


@pytest.mark.parametrize("n,p", [(4,1), (7,5), (16,11), (32,13)])
def test_manual_vjp_fp64(n,p):
    args = sample(n,p,"cpu",torch.float64)
    y = redistribute(*args, accelerated=False)
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y,args[:3],dy)
    with torch.no_grad():
        reference = analytical_reference(args,dy)
    for got, expected in zip(reference, grads):
        torch.testing.assert_close(got,expected,atol=1e-10,rtol=1e-9)


def _run(args, probe, fast):
    if fast:
        from shifted_attention._gw_redistribute_triton import apply
        y = apply(*args)
    else:
        y = redistribute(*args, accelerated=False)
    return y, *torch.autograd.grad(y,args[:3],probe)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires SM80+ CUDA")
@pytest.mark.parametrize("n,p", [(4,1),(7,5),(8,16),(16,17),(32,64),(64,128),(119,131),(128,257)])
def test_cuda_forward_vjp(n,p):
    assert not torch.backends.cuda.matmul.allow_tf32
    args = sample(n,p,"cuda",torch.float32)
    probe = torch.randn_like(args[0])
    expected = _run(args,probe,False)
    actual = _run(args,probe,True)
    print(f"fixed_mass N={n},P={p} max absolute [pi,ds,dpi,dk]="
          f"{[(x-y).abs().max().item() for x,y in zip(actual,expected)]}")
    torch.testing.assert_close(redistribute(*args), actual[0], atol=4e-6, rtol=5e-5)
    assert torch.equal(actual[0] > 0, args[1] > 0)
    torch.testing.assert_close(actual[0].sum(-1),args[1].sum(-1),atol=2e-6,rtol=1e-6)
    for name, x, y in zip(("pi", "ds", "dpi", "dk"), actual, expected):
        assert x.isfinite().all(), name
        torch.testing.assert_close(x,y,atol=3e-5,rtol=3e-4)
        if y.norm() > 1e-5:
            assert (x-y).norm()/y.norm() <= 2e-5, name


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires SM80+ CUDA")
@pytest.mark.parametrize("n,p", [(8,16),(32,256),(128,256)])
def test_cuda_measurement(n,p):
    args = sample(n,p,"cuda",torch.float32,b=1,heads=8)
    probe = torch.randn_like(args[0])
    times = {False:[], True:[]}
    for fast in times:
        for _ in range(5):
            _run(args,probe,fast)
    torch.cuda.synchronize()
    for _ in range(5):
        for fast in times:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for i in range(12):
                _run(args,probe,fast)
            end.record()
            end.synchronize()
            times[fast].append(start.elapsed_time(end)/12)
    native, fused = (statistics.median(times[fast]) for fast in (False, True))
    print(f"fixed_mass fwd+bwd N={n},P={p}: native={native:.4f}ms, fused={fused:.4f}ms,"
          f" speedup={native/fused:.2f}x")
