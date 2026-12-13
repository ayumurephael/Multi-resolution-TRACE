"""End-to-end contracts for Multi-resolution TRACE dual-view optimization."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from launch_trace.production import MR_RECIPE, admission
from shifted_attention.config import MultiResolutionConfig, TraceConfig, config_from_checkpoint
from shifted_attention.model import SRSAACER
from shifted_attention.profiling import forward_flops
from shifted_attention.train import (diagnostic_counts, execution_config, scaled_loss,
                                     task_weights, training_config)
from shifted_attention.view_schedule import view_work


def test_mr_training_contract():
    arch = MultiResolutionConfig.expected_architecture
    args = SimpleNamespace(system="F", fixture=False, patch_chunk=None, source_chunk=None,
                           channel_chunk=None, time_chunk=None, architecture_id=arch,
                           fusion_mode="split", stream_width=256)
    cfg = training_config(args)
    assert cfg == MultiResolutionConfig()
    assert MR_RECIPE[:4] == ["--architecture-id", arch, "--fusion-mode", "split"]
    for mode in ("split", "common", "none"):
        config = replace(cfg, fusion_mode=mode)
        assert config_from_checkpoint(asdict(config)) == config
    broken = asdict(cfg)
    broken.pop("statistics_version")
    with pytest.raises(ValueError):
        config_from_checkpoint(broken)
    with pytest.raises(ValueError):
        replace(cfg, token_input_features=24)
    args.architecture_id = TraceConfig.expected_architecture
    with pytest.raises(ValueError):
        training_config(args)


def test_global_losses_count_coordinates_and_ignore_unknown_values():
    cfg = MultiResolutionConfig()
    nan = float("nan")
    z = torch.tensor([[.1, -.3, nan], [nan, nan, .9], [nan, nan, nan]], requires_grad=True)
    u = torch.tensor([[.2, -.5], [nan, nan], [.4, nan]], requires_grad=True)
    batch = {"R": torch.tensor([[1., 0., nan], [nan, nan, 0.], [nan, nan, nan]]),
             "Y": torch.tensor([[0., 1.], [nan, nan], [0., nan]])}
    valid = (z.isfinite(), u.isfinite())
    assert diagnostic_counts(valid, cfg).tolist() == [3, 3]
    assert diagnostic_counts(valid, TraceConfig()).tolist() == [2, 3]
    totals = torch.tensor([3, 3, 4])
    output = {"root_logits": z, "anomaly_logits": u, "reconstruction_sse": torch.tensor(5.)}
    loss, _ = scaled_loss(output, batch, valid, task_weights(totals, 6), cfg)
    expected = (F.binary_cross_entropy_with_logits(z[valid[0]], batch["R"][valid[0]])
                + F.binary_cross_entropy_with_logits(u[valid[1]], batch["Y"][valid[1]]) + 5 / 4)
    torch.testing.assert_close(loss / 6, expected)
    loss.backward()
    for a, mask in zip((z, u), valid):
        assert torch.isfinite(a.grad).all() and not a.grad[~mask].any()
    zero, _ = scaled_loss({**output, "reconstruction_sse": torch.tensor(0.)}, batch,
                          tuple(torch.zeros_like(mask) for mask in valid),
                          task_weights(torch.zeros(3), 6), cfg)
    assert zero.item() == 0


@pytest.mark.parametrize("t,n", [(2049, 4), (8192, 128)])
def test_costs_count_only_fine_auxiliary_and_recurrence(t, n):
    cfg = MultiResolutionConfig()
    p = (t + 7) // 8
    k = round(n * (.15 * p - .15**p))
    mr = forward_flops(cfg, 1, t, n, k)
    original = forward_flops(TraceConfig(), 1, t, n, k)
    assert mr["native_patch_count"] == p
    assert mr["clean_patch_count"] == p + (p+7)//8 + (p+31)//32
    assert mr["atf_projection_and_gate"] > 0
    for key in ("root_readout", "slot_replay_work", "auxiliary_encoder", "auxiliary_decoder"):
        assert mr[key] == original[key]
    work = view_work(cfg, t, n)
    assert work["masked"] == mr["auxiliary"] + mr["native_tokenizer"]
    assert work["joint"] == work["clean"] + mr["auxiliary"]
    assert work["joint"] == mr["joint"] + mr["slot_replay_work"]


def test_production_tiles_equal_reference_forward_and_backward():
    torch.manual_seed(17)
    cfg = MultiResolutionConfig.fixture()
    assert cfg.source_chunk_size == 64
    runtime = execution_config(cfg, "adaptive-lag-v1")
    net = SRSAACER(cfg).double().train()
    wide = SRSAACER(runtime).double().train()
    wide.load_state_dict(net.state_dict())
    x = torch.randn(1, 519, 3, dtype=torch.float64)
    obs = torch.rand_like(x) > .1
    obs[0, 8:16, 0] = True
    clock = torch.arange(519, dtype=x.dtype)[None]
    channels = torch.ones(1, 3, dtype=torch.bool)
    chosen = torch.zeros(1, 3, 65, dtype=torch.bool)
    chosen[0, 0, 1] = True
    def execute(model):
        out = model(x, obs, clock, channels, reconstruction_mask=chosen)
        sums = (out["root_logits"].square().mean(), out["anomaly_logits"].square().mean(),
                out["reconstruction_sse"] / 8)
        sum(sums).backward()
        return out
    torch.testing.assert_close(execute(net), execute(wide), atol=1e-9, rtol=1e-7)
    for (name, a), b in zip(net.named_parameters(), wide.parameters()):
        assert a.grad is not None and b.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, atol=1e-9, rtol=1e-7, msg=name)


def test_admission_timing_under_budget_requires_six_full_measurements():
    ranks = [dict(rank=i, git_commit="sha", step_wall_seconds=[6.]*96,
                  allocated_mib=8000, reserved_mib=11000) for i in range(6)]
    receipt = dict(warmup_updates=8, measured_updates=96, ranks=ranks, start_step=0,
                   last_measured_step=104, cursor=2496, mean_seconds_per_update=5.)
    validation = dict(sha="sha", architecture_id=MultiResolutionConfig.expected_architecture,
                      normalization_mode="slot_channel_time", overhead_budget_hours=9.)
    decision = admission(receipt, "sha", validation)
    assert decision["conservative_hours"] == pytest.approx(64.)
    with pytest.raises(RuntimeError, match="72h"):
        admission(receipt, "sha", dict(validation, overhead_budget_hours=18.))
    with pytest.raises(ValueError):
        admission(dict(receipt, ranks=ranks[1:]), "sha", validation)
    with pytest.raises(ValueError):
        admission(dict(receipt, warmup_updates=7), "sha", validation)
