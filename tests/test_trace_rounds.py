"""Independent acceptance controls for the two-pass, full-window TRACE reader."""
from collections import OrderedDict
from dataclasses import replace
from hashlib import sha256
import math
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from shifted_attention import GainMultiResolutionConfig as Config, SRSAACER
from shifted_attention.model import two_round_readout
from shifted_attention.raw_replay import INDEX, RawReplay
from shifted_attention.train import scaled_loss


def test_two_round_max_after_centering_before_mixing():
    maps = torch.tensor([[[[4., 1., -5.], [-2., 2., 0.]],
                          [[-2., 2., 0.], [3., 1., -4.]]]]).transpose(-1, -2)
    valid = torch.ones_like(maps[:, 0], dtype=torch.bool)
    theta, bias = torch.tensor(0., requires_grad=True), torch.tensor(-3., requires_grad=True)
    result = two_round_readout(maps, valid, theta, bias)
    torch.testing.assert_close(result["root_round_scores"], torch.tensor([[[4., 2., 0.], [3., 2., 0.]]]))
    torch.testing.assert_close(result["root_scores"], torch.tensor([[3.5, 2., 0.]]))
    torch.testing.assert_close(result["root_logits"], torch.tensor([[.5, -1., -3.]]))
    torch.testing.assert_close(result["root_first_logits"], torch.tensor([[1., -1., -3.]]))
    for shift in (torch.tensor([20., -10.]), torch.tensor([-10., 20.])):
        other = two_round_readout(maps + shift, valid, theta, bias)
        torch.testing.assert_close(result["root_scores"], other["root_scores"])
    assert maps.mean(1).amax(-1).argmax() != result["root_scores"].argmax()


def test_partial_slots_all_missing_and_negative_peaks():
    scores = torch.tensor([[[-3., 10., -5., math.nan], [math.nan, 9., math.nan, math.nan],
                            [math.nan, 8., math.nan, math.nan], [math.nan] * 4]])
    maps = scores[:, None].repeat(1, 2, 1, 1).requires_grad_()
    theta, bias = torch.tensor(0.), torch.tensor(-2., requires_grad=True)
    z = two_round_readout(maps, scores.isfinite(), theta, bias)
    torch.testing.assert_close(z["root_logits"], torch.tensor([[-1., -2., -3., 0.]]))
    assert z["root_valid"].tolist() == [[True, True, True, False]]
    z["root_logits"].sum().backward()
    assert bias.grad.item() == 3 and maps.grad.isfinite().all()
    assert not maps.grad[~maps.isfinite()].count_nonzero()
    solo = scores[:, :1, [0, 2]]
    z = two_round_readout(solo[:, None].expand(-1, 2, -1, -1), solo.isfinite(), theta, bias)
    assert z["root_logits"].item() == -5.


def test_two_round_loss_and_global_mixing_derivative():
    theta, bias = torch.tensor(.73, requires_grad=True), torch.tensor(-.31, requires_grad=True)
    maps = torch.randn(3, 2, 4, 5, generator=torch.Generator().manual_seed(73), requires_grad=True)
    z = two_round_readout(maps, torch.ones_like(maps[:, 0], dtype=torch.bool), theta, bias)
    r = torch.tensor([[1., 0., 0., 1.], [0., 1., 0., 0.], [1., 0., 0., 0.]])
    ok = torch.tensor([[1, 1, 0, 1], [1, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
    y = torch.zeros((3, 1))
    z["anomaly_logits"] = y
    loss, _ = scaled_loss(z, {"R": r.masked_fill(~ok, torch.nan), "Y": y},
                          (ok, y.bool()), torch.tensor([1 / ok.sum(), 0.]), Config.fixture())
    primary = F.binary_cross_entropy_with_logits(z["root_logits"][ok], r[ok])
    auxiliary = F.binary_cross_entropy_with_logits(z["root_first_logits"][ok], r[ok])
    torch.testing.assert_close(loss, .8 * primary + .2 * auxiliary)
    loss.backward()
    d = (z["root_logits"].sigmoid() - r)[ok]
    delta = (z["root_round_scores"][:, 0] - z["root_round_scores"][:, 1])[ok]
    a = theta.sigmoid()
    torch.testing.assert_close(theta.grad, .8 * a * (1 - a) * (d * delta).mean())
    torch.testing.assert_close(bias.grad, .8 * d.mean() + .2 * (z["root_first_logits"].sigmoid() - r)[ok].mean())
    assert maps.grad[:, 0].abs().sum() and maps.grad[:, 1].abs().sum()
    assert not maps.grad[-1].count_nonzero()


def _literal_two_rounds(net, h, e, valid):
    """Positive masses and explicit GRU gates; no production attention, reduction or recurrence."""
    b, n, p, d = h.shape
    heads = net.config.readout_heads
    en = net.acer_enorm(e)
    key, value = [op(en).reshape(b, p, heads, d // heads) for op in (net.acer_k, net.acer_v)]
    support = valid[:, :, :, None, None] & valid.any(1)[:, None, None, None, :]
    pos, radius = torch.arange(p), net.config.acer_radius
    lag = net.acer_lag[:, (pos[:, None] - pos).clamp(-radius, radius) + radius].transpose(0, 1)
    keep = lambda x: x.masked_fill(~valid[..., None], 0.)
    state, memory, maps = keep(h), torch.zeros_like(h), []
    cell = net.gru_cell
    for _ in range(2):
        u = net.acer_qnorm(state)
        q = net.acer_q(u).reshape(b, n, p, heads, d // heads)
        pair = torch.einsum("bnphd,bvhd->bnphv", q, key) / math.sqrt(d // heads)
        mass = pair.masked_fill(~support, -torch.inf).exp()
        share = mass / mass.sum(1, keepdim=True).clamp_min(1e-20)
        biased = share * lag.exp()
        weights = biased / biased.sum(-1, keepdim=True).clamp_min(1e-20)
        context = torch.einsum("bnphv,bvhd->bnphd", weights, value).reshape_as(h)
        residual = keep(state + net.acer_out(net.acer_gate(u).sigmoid() * context))
        ir, iz, inn = F.linear(keep(net.gru_norm(residual)), cell.weight_ih, cell.bias_ih).chunk(3, -1)
        hr, hz, hn = F.linear(memory, cell.weight_hh, cell.bias_hh).chunk(3, -1)
        update = (iz + hz).sigmoid()
        memory = keep(update * memory + (1 - update) * (inn + (ir + hr).sigmoid() * hn).tanh())
        j = keep(residual + memory)
        state = keep(j + net.acer_ff(net.acer_ffnorm(j)))
        maps.append(net.root_score(state).squeeze(-1).masked_fill(~valid, 0.))
    z = torch.stack(maps, 1)
    peaks = []
    for batch in range(b):
        channels = []
        for i in range(n):
            slots = []
            for t in torch.where(valid[batch, i])[0]:
                row = z[batch, :, valid[batch, :, t], t]
                slots.append(z[batch, :, i, t] - (row.mean(-1) if row.shape[-1] > 1 else 0.))
            channels.append(torch.stack(slots).amax(0) if slots else z.new_zeros(2))
        peaks.append(torch.stack(channels, -1))
    peaks = torch.stack(peaks)
    lam = net.root_theta.sigmoid()
    logits = lam * peaks[:, 0] + (1 - lam) * peaks[:, 1] + net.root_bias
    return z, peaks, logits.masked_fill(~valid.any(-1), 0.)


@pytest.mark.parametrize("remat,tile", [(False, 32), (True, 2)])
def test_tiled_two_round_forward_and_backward_vs_literal(remat, tile):
    torch.manual_seed(72)
    cfg = replace(Config.fixture(), acer_backend="tiled", acer_query_tile=tile,
                  acer_channel_tile=2, acer_key_tile=2)
    net = SRSAACER(cfg).double().train()
    assert net.root_theta.item() == 0. and net.root_bias.item() == 0.
    exempt = {id(x) for x in net.decay_parameter_groups(.05)[1]["params"]}
    assert {id(net.root_theta), id(net.root_bias)} <= exempt
    with torch.no_grad():
        net.acer_lag.normal_(std=.2)
        net.root_theta.fill_(.7)
        net.root_bias.fill_(-.8)
    h = torch.randn(2, 4, 10, cfg.final_width, dtype=torch.double, requires_grad=True)
    e = torch.randn_like(h[:, 0], requires_grad=True)
    valid = torch.rand(h.shape[:-1]) > .3
    valid[0, :, 1] = False
    valid[1, 3] = False
    valid[1, :, 3] = False
    valid[1, 0, 3] = True
    actual = net.root_from_evidence(h, e, valid, remat, return_readout=True)
    maps, peaks, z = _literal_two_rounds(net, h, e, valid)
    for key, ref in (("root_rounds", maps), ("root_round_scores", peaks), ("root_logits", z)):
        torch.testing.assert_close(actual[key], ref, rtol=1e-9, atol=1e-10)
    leaves = [h, e] + [p for k, p in net.named_parameters() if k.startswith(("acer_", "gru_", "root_"))]
    signal = torch.randn_like(z)
    grads = torch.autograd.grad(actual["root_logits"], leaves, signal)
    expected = torch.autograd.grad(z, leaves, signal)
    for g, ref in zip(grads, expected):
        torch.testing.assert_close(g, ref, rtol=1e-8, atol=1e-10)
    assert not grads[0][~valid].count_nonzero() and not grads[1][~valid.any(1)].count_nonzero()


def test_raw_replay_reads_signed_physical_values_and_rejects_corruption(tmp_path):
    ds = RawReplay.__new__(RawReplay)
    ds.folder = tmp_path
    arrays = tmp_path / "arrays"
    arrays.mkdir()
    ds._maps, ds._raw_pid = OrderedDict(), os.getpid()
    ds.table = np.array([(b"a",), (b"b",)], dtype=[("id", "S32")])
    ds.raw = np.array([(b"a", 0, 2, 2, 8, 1, 0), (b"", -1, 0, 0, 0, 0, 0)], dtype=INDEX)
    x = np.array([[-3.e-21, 4.e13], [9., 5.]], dtype="<f8")
    side = (bytes([1] * 4) + np.array([0., 1.], dtype="<f8").tobytes() +
            bytes([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1]))
    (arrays / "0000000.f64").write_bytes(bytes(8) + x.tobytes())
    (arrays / "0000000.u8").write_bytes(bytes(1) + side)
    ds._hashes = np.array([sha256(x).digest() + sha256(side).digest()], dtype="V64")
    row = ds[(5, 0)]
    assert row["ordinal"] == 5 and row["index"] == 0 and row["R"].tolist() == [False, True]
    assert row["time"].tolist() == [0., 1.] and np.array_equal(row["values"].numpy(), x)
    with pytest.raises(KeyError):
        ds[1]
    ds._hashes[0] = bytes(64)
    with pytest.raises(ValueError, match="payload checksum"):
        ds[0]
