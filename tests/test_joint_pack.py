"""Pair packing must preserve support, objectives and the full parameter VJP."""
import pytest
import torch

from shifted_attention.config import JointConfig
from shifted_attention.joint_pack import pack_small
from shifted_attention.joint_step import Objective, prepare_primary
from shifted_attention.model import SRSAACER
from shifted_attention.train import task_weights


def _row(t, n, uid):
    g = torch.Generator().manual_seed(uid)
    x = torch.randn(t, n, generator=g, dtype=torch.double)
    seen = torch.rand(t, n, generator=g) > .14
    if n > 1:
        x[:, -1] = 12.5
        seen[:9, 0] = False
    data = dict(values=x, observed=seen, channel_valid=torch.ones(n, dtype=torch.bool),
                time=10**8+torch.rand(t, generator=g, dtype=torch.double).cumsum(0),
                R=torch.arange(n) == 0, R_known=torch.arange(n) != 2,
                E=torch.ones(n, dtype=torch.bool), Y=torch.arange(t) > t//2,
                Y_known=torch.arange(t) % 3 != 0)
    return prepare_primary(data, "joint", uid, 17)


def test_pack_limits_and_untouched_work():
    a, _ = _row(512, 4, 5)
    b, _ = _row(512, 8, 6)
    c, _ = _row(512, 1, 7)
    work = [("joint", a), ("short", a), ("joint", b), ("pair", {}), ("joint", c),
            ("masked", b), ("clean", b)]
    assert pack_small(work, 0) is work
    assert len(pack_small(work, 1)) == len(work)
    reduced = pack_small(work, 2)
    assert reduced[0][1]["values"].shape == (2, 512, 8)
    assert len(reduced) == len(work)-1
    assert all(x is work[i] for x, i in zip(reduced[1:], [1, 3, 4, 5, 6]))
    assert len(pack_small([("joint", c), ("joint", a)], 12)) == 2


@pytest.mark.parametrize("left,right", [
    ((83, 4), (83, 4)), ((111, 1), (129, 1)),
    ((255, 4), (289, 8)), ((291, 8), (257, 4)),
])
def test_joint_pair_predictions_and_gradients(left, right):
    torch.manual_seed(17)
    net = SRSAACER(JointConfig.fixture(), activation_extra_gib=2).double().train()
    obj = Objective(net)
    a, c1 = _row(*left, 101)
    b, c2 = _row(*right, 204)
    work = [("joint", a), ("joint", b)]
    ((kind, packed),) = pack_small(work, 2)
    assert kind == "joint"
    assert packed["rca"].sum() == (c1+c2)[0]
    assert packed["ad"].sum() == (c1+c2)[1]
    for i, original in enumerate((a, b)):
        for name, tensor in original.items():
            index = (i, *(slice(0, d) for d in tensor.shape[1:]))
            torch.testing.assert_close(packed[name][index], tensor[0], atol=0, rtol=0)
    weights = task_weights(c1+c2, 6)
    def run(items):
        net.zero_grad(set_to_none=True)
        rows, logs = [], []
        def collect(_, args, out):
            rows.append({k: v.detach() for k, v in out.items()})
        handle = net.register_forward_hook(collect)
        try:
            for name, batch in items:
                loss, log = obj(name, batch, weights, 6)
                loss.backward()
                logs.append(log)
        finally:
            handle.remove()
        gradients = {name: p.grad.clone() for name, p in net.named_parameters() if p.grad is not None}
        return rows, sum(logs), gradients
    seq, logs, ref = run(work)
    (joined,), totals, actual = run([(kind, packed)])
    assert totals[5] == (c1+c2)[2]
    for i, (t, n) in enumerate((left, right)):
        for name, size in [("root_round_logits", n), ("anomaly_logits", t),
                           ("root_valid", n), ("anomaly_valid", t)]:
            torch.testing.assert_close(joined[name][i, ..., :size], seq[i][name][0],
                                       rtol=1e-8, atol=1e-9)
        assert not joined["root_valid"][i, n:].any()
        assert not joined["anomaly_valid"][i, t:].any()
    torch.testing.assert_close(totals, logs, rtol=1e-6, atol=1e-6)
    assert actual.keys() == ref.keys() and ref
    for key in ref:
        torch.testing.assert_close(actual[key], ref[key], rtol=1e-7, atol=1e-8,
                                   msg=lambda error: f"{key}: {error}")
