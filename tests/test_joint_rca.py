"""Independent probability-space checks of Appendix E, including the CUDA VJP."""
from dataclasses import replace

import pytest
import torch

from shifted_attention.acer_slot import slot_with_mass
from shifted_attention.config import JointConfig
from shifted_attention.joint_rca import receiver_start
from shifted_attention.model import SRSAACER


def _oracle(q, k, v, valid, evidence, lag, start):
    # Only small, nonsaturated test vectors. Explicit probability products ensure
    # independence of both the masked LSE and clipped-lag prefix count algorithms.
    score = torch.einsum("bhnud,bhvd->bhnuv", q, k) * q.size(-1)**-.5
    a = score.exp() * valid[:, None, :, :, None]
    beta = a / a.sum(2, keepdim=True).clamp_min(1e-100)
    r = lag.size(-1) // 2
    target = start + torch.arange(q.size(-2), device=q.device)
    idx = (target[:, None] - torch.arange(k.size(-2), device=k.device)).clamp(-r, r) + r
    prior = lag[:, idx][None, :, None].exp() * evidence[:, None, None, None, :]
    unnorm = beta * prior
    alpha = unnorm / unnorm.sum(-1, keepdim=True).clamp_min(1e-100)
    context = torch.einsum("bhnuv,bhvd->bhnud", alpha, v)
    ratio = valid.sum(1)[:, None, None] * unnorm.sum(-1) / prior.sum(-1).clamp_min(1e-100)
    return context, torch.where(ratio > 0, ratio, 1.).log()


def _case(n, radius, device="cpu", backend="tiled"):
    torch.manual_seed(9376)
    b, h, u, p, d = 3, 2, 17, 41, 64
    valid = torch.rand(b, n, u, device=device) > .25
    ev = torch.rand(b, p, device=device) > .25
    ev[1:] = False
    ev[1, 23] = True
    valid[0, :, :2] = False
    valid[0, 0, 0] = True
    valid[1, :, 3] = True
    shapes = [(b, h, n, u, d), (b, h, p, d), (b, h, p, d), (h, 2*radius+1)]
    args = [torch.randn(s, device=device, dtype=torch.float64) for s in shapes]
    if device == "cuda":
        args = [x.bfloat16().float() for x in args[:3]] + [args[-1].float()]
    probes = (torch.randn_like(args[0]), torch.randn_like(args[0][..., 0]))

    def compute(xs, reference):
        q, k, v, lag = xs = [x.detach().requires_grad_() for x in xs]
        inputs = q, k, v, valid, ev, lag, 11
        out = _oracle(*inputs) if reference else slot_with_mass(
            *inputs, backend=backend, key_tile=32 if device == "cuda" else 7)
        return *out, *torch.autograd.grad(out, xs, tuple(g.to(q) for g in probes))

    expected = compute([x.double() for x in args], True)
    actual = compute(args, False)
    if device == "cuda":
        rel = [(x.double()-y).norm().item()/max(y.norm().item(),1e-8) for x,y in zip(actual, expected)]
        print(f"ACER N={n} relative L2 [C,D,Q,K,V,b]={rel},"
              f" lag shift residual={actual[-1].sum(-1).abs().max().item():.4g}")
    for name, x, y in zip(("context", "D", "dq", "dk", "dv", "db"), actual, expected):
        assert x.isfinite().all(), name
        if device == "cuda" and y.norm() > 1e-6:
            assert (x.double() - y).norm() / y.norm() <= .02, name
        else:
            tol = 2e-5 if device == "cuda" else 1e-10
            torch.testing.assert_close(x.double(), y, atol=tol, rtol=tol)
    c, D, dq, dk, dv, db = actual
    for x in (c, D, dq, dk, dv):
        assert x[2].count_nonzero() == 0
    assert D[0, :, :, :2].count_nonzero() == 0
    assert db.sum(-1).abs().max() < (1e-3 if device == "cuda" else 1e-9)
    if n > 1:
        assert dq[1].norm() > 1e-4 and dk[1].norm() > 1e-4
    else:
        assert D.count_nonzero() == 0


@pytest.mark.parametrize("n,radius", [(1, 8), (7, 0), (7, 8), (129, 3)])
def test_competitive_slot_and_vjp(n, radius):
    _case(n, radius)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an SM80+ GPU")
@pytest.mark.parametrize("n", [7, 35, 128])
def test_cuda_joint_slot_and_vjp(n):
    _case(n, 8, "cuda", "triton")


def test_joint_slot_gradcheck():
    torch.manual_seed(15)
    shapes = [(1, 1, 3, 2, 4), (1, 1, 5, 4), (1, 1, 5, 4), (1, 3)]
    args = [torch.randn(s, dtype=torch.double, requires_grad=True) for s in shapes]
    valid = torch.tensor([[[True, True], [True, False], [True, True]]])
    evidence = torch.tensor([[False, True, False, True, True]])

    def f(q, k, v, lag):
        return slot_with_mass(q, k, v, valid, evidence, lag, 2, backend="tiled", key_tile=2)

    assert torch.autograd.gradcheck(f, args, fast_mode=True)


def test_receiver_uses_stream_halves_and_effective_length():
    pre = torch.zeros(1, 2, 4, 6, dtype=torch.double, requires_grad=True)
    post = torch.ones_like(pre, requires_grad=True)
    ab = torch.tensor([[1., 2.], [-2., 3.]], dtype=pre.dtype, requires_grad=True)
    valid = torch.tensor([[[True]*4, [True]+[False]*3]])
    result = receiver_start(pre, post, valid, ab)
    expect = torch.tensor([[1.4, -1.4], [1., -2.]], dtype=pre.dtype).sigmoid().repeat_interleave(3, 1)
    torch.testing.assert_close(result[0, :, 0], expect)
    assert result[0, 1, 1:].count_nonzero() == 0
    result.sum().backward()
    for x in (pre, post, ab):
        assert x.grad.norm() > 0


def _net(**opts):
    cfg = replace(JointConfig.fixture(), **opts)
    return SRSAACER(cfg).double().train()


def test_tokenize_matches_first_encoder_grid():
    net = _net()
    with torch.no_grad():
        net.scale_meta.weight.normal_()
    x = torch.randn(1,19,4,dtype=torch.double)
    seen = torch.rand_like(x) > .19
    seen[:, :8, 3] = False
    ts = torch.arange(x.size(1), dtype=torch.double)[None]
    channels = torch.ones(1,4,dtype=torch.bool)
    expected = net.tokenize(x,seen,ts,channels)[0]
    calls = []
    handle = net.blocks[0].register_forward_pre_hook(lambda _, args: calls.append(args[0]))
    try:
        net(x,seen,ts,channels,tasks="rca")
    finally:
        handle.remove()
    torch.testing.assert_close(calls[0], expected)


def test_single_evidence_nonzero_gate_update_and_qk_recovery():
    torch.manual_seed(32)
    net = _net()
    h = torch.randn(1, 4, 1, net.config.final_width, dtype=torch.double)
    E = torch.randn_like(h[:, 0])
    valid = torch.ones(h.shape[:-1], dtype=torch.bool)
    assert not net.acer_competition.weight.count_nonzero()
    for init in (True, False):
        net.zero_grad(set_to_none=True)
        out = net.joint_root(h, h, E, valid, return_blocks=True)
        out["root_blocks"][:, :, 0].sum().backward()
        assert net.acer_competition.weight.grad.norm() > 1e-8
        for p in (net.acer_q.weight, net.acer_k.weight):
            if init:
                assert p.grad.abs().max() == 0
            else:
                assert p.grad.norm() > 1e-8
        assert net.acer_lag.grad.abs().max() < 1e-10
        with torch.no_grad():
            net.acer_competition.weight.normal_(std=.2)


def test_global_pooling_strip_and_checkpoint_equivalence():
    torch.manual_seed(624)
    full = _net(acer_backend="dense")
    split = _net(acer_backend="tiled", acer_query_tile=3, acer_key_tile=2, acer_channel_tile=2)
    with torch.no_grad():
        full.acer_competition.weight.normal_(std=.2)
        full.acer_receiver_ab.normal_()
        full.acer_lag.normal_()
    split.load_state_dict(full.state_dict())
    shape = 3, 5, 8, full.config.final_width
    pre = torch.randn(shape, dtype=torch.double)
    post = torch.randn_like(pre)
    E = torch.randn_like(pre[:, 0])
    valid = torch.rand(shape[:-1]) > .3
    valid[1:] = False
    valid[1, :3, 5] = True
    probe = torch.randn(3, 3, 5, dtype=pre.dtype)

    def compute(net, remat):
        args = [x.clone().requires_grad_() for x in (pre, post, E)]
        result = net.joint_root(*args, valid, remat, return_blocks=True)
        present = valid.any(-1)
        assert torch.equal(result["root_valid"], present)
        rounds = result["root_round_logits"]
        prob = result["root_prob"]
        torch.testing.assert_close(prob, rounds.sigmoid().mean(1) * present)
        torch.testing.assert_close(prob, result["root_logits"].sigmoid() * present)
        assert result["root_logits"][~present].count_nonzero() == 0
        blocks = result["root_blocks"]
        assert blocks.shape == (3, 3, 5, 8)
        for b, n in present.nonzero():
            expected = blocks[b, :, n, valid[b, n]].exp().mean(-1).log()
            torch.testing.assert_close(rounds[b, :, n], expected)
        (rounds * probe).sum().backward()
        grads = {k: p.grad for k, p in net.named_parameters() if p.grad is not None}
        assert all(grads[k].norm() > 0 for k in (
            "acer_receiver_ab", "acer_q.weight", "acer_lag", "acer_competition.weight", "gru_cell.weight_ih"))
        grads.update({str(i): x.grad for i, x in enumerate(args)})
        return {**result, **grads}

    expected, actual = compute(full, False), compute(split, True)
    assert expected.keys() == actual.keys()
    for k in actual:
        torch.testing.assert_close(actual[k], expected[k], atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("rounds,source", [(1, "pre"), (2, "post"), (3, "post")])
def test_matched_round_controls(rounds, source):
    net = _net(rca_rounds=rounds, receiver=source, competition_log_mass=False, rca_inference="last")
    h = torch.randn(1, 4, 7, net.config.final_width, dtype=torch.double)
    E = torch.randn_like(h[:, 0])
    valid = torch.ones(h.shape[:-1], dtype=torch.bool)
    out = net.joint_root(h, h * 2, E, valid, return_blocks=True)
    assert out["root_round_logits"].shape == (1, rounds, 4)
    torch.testing.assert_close(out["root_logits"], out["root_round_logits"][:, -1])
    if rounds == 3:
        k, v = [op(net.acer_enorm(E)).unflatten(-1, (net.config.readout_heads, -1)).transpose(1, 2)
                for op in (net.acer_k, net.acer_v)]
        legacy = net._trace_strip(h * 2, k, v, valid, valid.any(1), 0, "auto")
        torch.testing.assert_close(out["root_blocks"][:, -1], legacy)
