"""Equivalence and execution-count checks for bounded four-way primary packing."""
import torch

from shifted_attention.config import JointConfig
from shifted_attention.joint_checks import PROFILE
from shifted_attention.joint_pack import pack_fast, pack_small
from shifted_attention.joint_step import Objective, prepare_primary
from shifted_attention.model import SRSAACER
from shifted_attention.train import execution_config, task_weights


def _small_work(shapes):
    total = torch.zeros(3, dtype=torch.int64)
    jobs = []
    for uid, (t,n) in enumerate(shapes, 2017):
        g = torch.Generator().manual_seed(uid)
        x = torch.randn(t, n, generator=g, dtype=torch.float64)
        x[:, -1] = 5.
        seen = torch.rand(t, n, generator=g) > .25
        seen[:8, 0] = False
        row = dict(values=x, time=torch.arange(t, dtype=torch.float64)+1.e9,
                   observed=seen, channel_valid=torch.ones(n, dtype=torch.bool),
                   R=torch.arange(n) == 1, R_known=torch.arange(n) != 2,
                   E=torch.arange(n) != 0, Y=torch.arange(t) >= t//2,
                   Y_known=torch.arange(t) % 5 != 0)
        b, counts = prepare_primary(row, "joint", uid, 17)
        total += counts
        jobs.append(("joint", b))
    return jobs, total


def test_four_way_fp32_update_equivalence():
    torch.manual_seed(17)
    cfg = execution_config(JointConfig(), PROFILE)
    net = SRSAACER(cfg, activation_extra_gib=2, execution_profile=PROFILE).train()
    objective = Objective(net)
    work, counts = _small_work([(113,4), (127,8), (193,4), (189,8)])
    packed = pack_fast(work, 2)
    assert len(packed) == 1
    row = packed[0][1]
    assert row["values"].shape == (4,193,8)
    assert row["rca"].sum() == counts[0] and row["ad"].sum() == counts[1]
    for i, (_, item) in enumerate(work):
        for key, tensor in item.items():
            got = row[key][(i, *(slice(d) for d in tensor.shape[1:]))]
            torch.testing.assert_close(got, tensor[0], atol=0, rtol=0)
    weights = task_weights(counts, 6)

    def run(jobs):
        objective.zero_grad(set_to_none=True)
        logs = []
        for kind, batch in jobs:
            loss, log = objective(kind, batch, weights, 6, connect=True)
            loss.backward()
            logs.append(log)
        gradients = torch.cat([p.grad.flatten() for p in net.parameters() if p.requires_grad])
        return torch.stack(logs).sum(0), gradients

    before, ref = run(work)
    after, grad = run(packed)
    assert before[5] == after[5] == counts[2]
    torch.testing.assert_close(after, before, atol=1.e-5, rtol=2.e-5)
    error = (grad-ref).norm()/ref.norm()
    print(f"four-way FP32 gradient relative L2={error.item():.8g}")
    assert torch.isfinite(grad).all() and error < 5.e-5


def _shapes(items):
    return [("joint", {"values": torch.empty(1,t,n)}) for t,n in items]


def test_small_rank_execution_counts_and_geometry():
    # Independent joint geometries from the first eight narrow-rank updates.
    updates = [
        [(512,64),(512,64),(1024,16),(698,8),(256,8)],
        [(512,64),(1024,32),(2048,8),(1464,8),(512,16),(512,4),(1024,1)],
        [(2048,16),(1024,16),(207,64),(1024,8),(1024,4),(512,8),(2048,1)],
        [(256,128),(512,64),(1024,8),(256,4),(208,1)],
        [(256,128),(256,128),(2048,16),(4096,4),(512,32),(256,32)],
        [(256,128),(2048,8),(1456,8),(803,8),(191,16)],
        [(1902,16),(256,64),(256,64),(1024,16),(2048,4),(256,32),(512,8),(512,1)],
        [(1024,32),(1024,32),(256,64),(512,32),(512,32),(490,32),(2048,4),(256,16)],
    ]
    original = small = fast = 0
    for shapes in updates:
        work = _shapes(shapes)
        original += len(work)
        small += len(pack_small(work, 1))
        groups = pack_fast(work, 1)
        fast += len(groups)
        assert sum(b["values"].shape[0] for _,b in groups) == len(work)
        for _,batch in groups:
            b,t,n = batch["values"].shape
            assert 1 <= b <= 4
            if b > 1:
                assert t <= 2048 and b*((t+7)//8)*8*n <= 65536
    print(f"narrow-rank joint calls: singleton={original} pair={small} fast={fast}")
    assert fast < small <= original


def test_guardrails_single_channel_large_unknown_and_special_cases():
    single = _shapes([(123,1), (127,1), (129,1)])
    multi = _shapes([(127,4), (130,4)])
    specials = [("pair", {}), ("short", {}), ("clean", {}), ("masked", {})]
    jobs = single+specials+multi
    assert pack_fast(jobs, 0) is jobs
    result = pack_fast(jobs, 6)
    assert result[0][1]["values"].shape == (3,129,1)
    assert result[-1][1]["values"].shape == (2,130,4)
    assert all(item is old for item, old in zip(result[1:-1], specials))
    large = _shapes([(2048,32), (2048,32), (2049,1), (2049,1)])
    assert len(pack_fast(large, 20)) == 4
    unknown = _shapes([(128,4)]*4)
    for _, batch in unknown:
        batch["extra"] = torch.tensor([1])
    assert all(a is b for a,b in zip(unknown, pack_fast(unknown, 6)))
