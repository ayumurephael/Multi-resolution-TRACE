"""Appendix C. Least-squares oracle, row guarantees and end-to-end VJPs."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from shifted_attention.config import GainMultiResolutionConfig, JointConfig
from shifted_attention.gw_mm import solve_mm
from shifted_attention.gw_srsa import GainSRSA, redistribute


def oracle(s, pi, k, ko, count, visible, mode):
    """One head and slot. Solve the additive fit by SVD, without its closed form."""
    active = visible.any(-1)
    n = len(s)
    mask = np.outer(active, active) & ~np.eye(n, dtype=bool)
    complete = active.sum() >= 3 and np.all(count[mask] > 0)
    r = np.zeros_like(s)
    if complete:
        i, j = np.where(mask)
        design = np.column_stack([np.eye(n)[i], np.eye(n)[j]])
        fit = np.linalg.lstsq(design, s[mask], rcond=None)[0]
        r[mask] = s[mask] - design @ fit
    h = r / max(np.abs(r).max(), 1.)
    w = np.zeros_like(k)
    fallbacks = 0
    for j in range(n):
        if not ko[:, j].any():
            continue
        u = k[ko[:, j], j]
        v = u - u.mean(0)
        if np.linalg.norm(v) < .01 * np.linalg.norm(u):
            v = u
            fallbacks += 1
        w[ko[:, j], j] = v / np.linalg.norm(v)
    vectors = w.transpose(1, 0, 2).reshape(n, -1)
    gram = (vectors @ vectors.T)**2
    result = np.zeros_like(pi)
    for i, old in enumerate(pi):
        use = old > 0
        if use.any():
            logweight = np.log(old[use])
            if mode != "gram_only":
                logweight += h[i, use]
            if mode != "affinity_only":
                logweight -= old @ gram[:, use]
            prob = np.exp(logweight - logweight.max())
            result[i, use] = prob * (old.sum() / prob.sum())
    return result, r, h, gram, complete, fallbacks / max(1, ko.any(0).sum())


def cases(n, p, device="cpu", dtype=torch.double):
    """Independent edge masks per head. Source invisibility and projection failure differ."""
    torch.manual_seed(928+n+p)
    b, h, t = 5, 2, 2
    vis = torch.ones(b, n, p, dtype=torch.bool)
    vis[1, -1] = False  # padding
    vis[2] = torch.rand(n, p) > .65
    vis[3] = False  # empty graph
    ko = vis.transpose(1,2)[:,None,None].expand(-1,h,t,-1,-1).clone()
    ko[0, 1, 0, :, 0] = False  # exactly one slot loses a source
    k = torch.randn(*ko.shape, 4, dtype=torch.double)
    k[4] = k[4, :, :, :1].clone()  # all valid sources temporally constant
    if n >= 2:
        k[0, 0, :, :, 1] = -k[0, 0, :, :, 0]
    k = torch.nn.functional.normalize(k, dim=-1) * ko[..., None]
    count = vis[:,None,None].int() @ ko.int()
    count.diagonal(dim1=-2, dim2=-1).zero_()
    s = torch.rand(count.shape, dtype=torch.double) * 2 - 1.
    s[4] = (s[4] + s[4].mT)/2
    s = s.masked_fill(count == 0, 0.)
    pi = torch.rand_like(s).masked_fill(count == 0, 0.)
    pi[pi < .15] = 0.
    pi = pi / pi.sum(-1,keepdim=True).clamp_min(1.) * .8
    return tuple(x.to(device=device, dtype=dtype if x.is_floating_point() else x.dtype)
                 for x in (s, pi, k, ko, count, vis))


def _check(n, p, mode, device="cpu", dtype=torch.double):
    args = cases(n, p, device, dtype)
    for x in args[:3]:
        x.requires_grad_()
    new, info = redistribute(*args, mode=mode, report=True)
    tol = 5e-6 if dtype == torch.float32 else 1e-10
    s, pi, k, ko, count, vis = (x.detach().cpu().numpy() for x in args)
    actual = (new, *(info[name] for name in ("pair_residual", "pair_correction", "gram_residual",
                                             "complete_graph", "fallback_rate")))
    result, r, h, g, full, rate = outputs = tuple(x.detach().cpu().numpy() for x in actual)
    for i in np.ndindex(*s.shape[:3]):
        ref = oracle(s[i].astype(float), pi[i].astype(float), k[i].astype(float), ko[i],
                     count[i], vis[i[0]], mode)
        for val, expected in zip(outputs, ref):
            np.testing.assert_allclose(val[i], expected, atol=tol, rtol=tol)
    assert np.array_equal(result > 0, pi > 0)
    assert np.all(np.linalg.eigvalsh(g) >= -tol)
    np.testing.assert_allclose(result.sum(-1), pi.sum(-1), atol=tol, rtol=tol)
    np.testing.assert_allclose(r.sum(-1), 0., atol=tol)
    np.testing.assert_allclose(r.sum(-2), 0., atol=tol)
    if n >= 3:
        assert full[0, 0].all() and not full[0, 1, 0] and full[0, 1, 1]
    if n == 3:
        np.testing.assert_allclose(r[4], 0., atol=tol)  # symmetric three-node graph
    if mode == "fixed_mass_v1":
        mass = pi.sum(-1, keepdims=True)
        old, updated = (x / np.where(mass > 0, mass, 1.) for x in (pi, result))
        def objective(v):
            return ((h - .5 * mass * (v @ g)) * v).sum(-1)
        bound = (1. - mass[..., 0] / 2.) * np.abs(updated - old).sum(-1)**2
        assert (objective(updated) - objective(old) - bound).min() >= -tol
    new.square().sum().backward()
    for x in args[:3]:
        if x.grad is not None:
            assert x.grad.isfinite().all()


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("p", [1, 2, 17])
def test_projection_residual_and_mass(n, p):
    _check(n, p, "fixed_mass_v1")


@pytest.mark.parametrize("mode", ["fixed_mass_v1", "affinity_only", "gram_only"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires GPU"))])
def test_route_controls_float32(mode, device):
    _check(7, 13, mode, device, torch.float32)


def test_equivariance_additive_projection_and_row_mass_derivative():
    args = cases(8, 9)
    s, pi, k, ko, count, vis = args
    pi.requires_grad_()
    base = redistribute(*args)
    perm = torch.randperm(8)
    take = lambda x: x[..., perm, :][..., perm]
    perturbed = s + torch.randn_like(s[..., :1]) + torch.randn_like(s[..., :1, :])
    output = redistribute(take(perturbed), take(pi), k[..., perm, :],
                          ko[..., perm], take(count), vis[:, perm])
    torch.testing.assert_close(take(base), output)
    probe = torch.randn_like(base[..., :1])
    grad = torch.autograd.grad((probe * base).sum(), pi)[0]
    torch.testing.assert_close(grad[pi > 0], probe.expand_as(pi)[pi > 0])


def test_derivatives_and_composition_with_three_live_mm_projections():
    s, pi, k, ko, count, vis = (x[:1, :1, :1].clone() if x.ndim > 3 else x[:1].clone()
                                for x in cases(5, 4))
    legal = count > 0
    pi = pi + .05 * legal
    pi = .7 * pi / pi.sum(-1, keepdim=True)
    s, pi, k = (x.requires_grad_() for x in (s, pi, k))

    def single(s, pi, k):
        return redistribute(s, pi.masked_fill(~legal, 0.), k, ko, count, vis)

    assert torch.autograd.gradcheck(single, (s, pi, k))

    def composed(s, k, gamma, cut):
        unit = torch.nn.functional.normalize(k, dim=-1)
        v = torch.nn.functional.normalize(unit.transpose(3, 4).flatten(-2), dim=-1)
        g = (v @ v.mT).square()
        gain = (s-cut).relu().masked_fill(~legal, 0.)
        mm, null = solve_mm(gain, g, gamma, accelerated=False)
        return single(s, mm, unit), null

    gamma = torch.ones((1,1,1,1,1), dtype=s.dtype, requires_grad=True)
    cut = torch.tensor(-.2, dtype=s.dtype, requires_grad=True)
    assert torch.autograd.gradcheck(composed, (s, k, gamma, cut))


@pytest.mark.parametrize("n", [1, 2, 7])
def test_layer_diagnostics_and_old_route_compatibility(n):
    torch.manual_seed(1434)
    old = GainSRSA(GainMultiResolutionConfig.fixture()).double()
    inputs = torch.randn(2, n, 11, 16, dtype=torch.double)
    visible = torch.ones_like(inputs[..., 0], dtype=torch.bool)
    visible[1] = False
    baseline = old.route_weights(inputs, visible)
    for mode in ("off", "fixed_mass_v1", "affinity_only", "gram_only"):
        net = GainSRSA(replace(JointConfig.fixture(), route_refinement=mode)).double()
        net.load_state_dict(old.state_dict())
        report = net.route_weights(inputs, visible)
        live, null = net._routes(inputs, visible)
        assert len(report["iterations"]) == 3
        torch.testing.assert_close(null, baseline["null"])
        torch.testing.assert_close(live, report["weights"])
        torch.testing.assert_close(live.sum(-1)+null, torch.ones_like(null))
        if mode == "off":
            torch.testing.assert_close(live, baseline["weights"], rtol=0, atol=0)
        else:
            torch.testing.assert_close(report["weights_mm"], baseline["weights"])
            torch.testing.assert_close(report["iterations"][-1], report["weights_mm"])
            torch.testing.assert_close(report["row_mass"], live.sum(-1))
            if n >= 3:
                assert not torch.allclose(live, baseline["weights"])
            else:
                torch.testing.assert_close(live, baseline["weights"])
