"""Integration of the gain-weighted route, native-only decoder, and release format."""
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from shifted_attention import GainMultiResolutionConfig as Gain, MultiResolutionConfig, SRSAACER
from shifted_attention.config import config_from_checkpoint
from shifted_attention.evaluation.inference import Predictor, export_checkpoint, _drop_localizer
from shifted_attention import multiresolution as mr


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def batch(t=257):
    torch.manual_seed(17)
    x = torch.randn(2, t, 4, dtype=torch.double)
    obs = torch.rand_like(x) > .2
    obs[:, 0] = True
    obs[:, 8:16, 0] = True
    obs[:, 19:28] = False
    x[0, :, -1] = 1.
    clock = 1.e10 + (.1 + torch.rand_like(x[..., 0])).cumsum(1)
    channels = torch.ones(2, 4, dtype=torch.bool)
    channels[1, -1] = False
    rows = torch.ones_like(clock, dtype=torch.bool)
    rows[1, max(1, t//2):] = False
    return x, obs, clock, channels, rows


def test_gain_config_and_dispatch():
    from shifted_attention.gw_srsa import GainSRSA
    cfg = Gain()
    assert config_from_checkpoint(asdict(cfg)) == cfg
    assert cfg.is_trace and cfg.final_width == cfg.gru_hidden_size == 512
    for name, value in (("architecture_id", MultiResolutionConfig.expected_architecture),
                        ("mm_steps", 4), ("eps_mm", 0.), ("route_version", "softmax"),
                        ("point_head_version", "v1"), ("loss_version", "v1"),
                        ("fusion_mode", "common"), ("gru_hidden_size", None),
                        ("stream_width", 192), ("blocks", 1), ("lme_sources", 0),
                        ("extra", "unknown"), ("gru_precision", "bf16_matmul_fp32_state")):
        with pytest.raises((ValueError, TypeError)):
            config_from_checkpoint({**asdict(cfg), name: value})
    for name in ("loss_version", "initial_threshold", "point_head_version", "mm_steps", "route_version"):
        malformed = asdict(cfg)
        del malformed[name]
        with pytest.raises(ValueError):
            config_from_checkpoint(malformed)
    with pytest.raises(ValueError):
        SRSAACER(cfg, execution_profile="adaptive-lag-v1")
    model = SRSAACER(cfg, execution_profile="gw-srsa-tiled-v2")
    assert all(isinstance(b.channel_attention, GainSRSA) for b in model.blocks)
    assert not hasattr(model, "coarse") and not hasattr(model, "root_pool")
    assert tuple(model.atf.layers[0].keys()) == ("1", "8")
    assert tuple(model.atf.layers[1].keys()) == ("1",)
    assert all(g.scales == (1, 8, 32) for g in model.atf.layers[1]["1"])
    assert sum(p.numel() for p in model.atf.parameters()) == 759_094
    assert sum(p.numel() for p in model.parameters()) == 33_161_347
    decay, exempt = model.decay_parameter_groups(.05)
    excluded = {id(p) for p in exempt["params"]}
    for block in model.blocks:
        for name in ("theta", "eta", "xi"):
            assert id(getattr(block.channel_attention, name)) in excluded
    model.remove_reconstruction_head()
    assert sum(p.numel() for p in model.parameters()) == 32_635_266
    _drop_localizer(model)
    assert sum(p.numel() for p in model.parameters()) == 23_176_951


@pytest.mark.parametrize("t", [1, 7, 8, 9, 63, 64, 65, 255, 256, 257])
def test_gain_fine_only_masks_tasks_and_padding(t, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Old multi-decoder aggregation must not run")
    monkeypatch.setattr(mr, "equivalent", forbidden)
    net = SRSAACER(Gain.fixture()).double().eval()
    x, obs, clock, channels, rows = batch(t)
    valid = obs & rows[..., None] & channels[:, None]
    idx = torch.tensor([3, 0, 1, 2])
    with torch.no_grad():
        both = net(x, obs, clock, channels, rows)
        other = net(x[:, :, idx], obs[:, :, idx], clock, channels[:, idx], rows)
        torch.testing.assert_close(other["anomaly_logits"], both["anomaly_logits"])
        torch.testing.assert_close(other["root_logits"], both["root_logits"][:, idx])
        changed = x.masked_fill(~valid, torch.nan)
        assert torch.equal(both["anomaly_valid"], valid.any(2))
        assert torch.equal(both["root_valid"], valid.any(1))
        for task, prefix in (("tsad", "anomaly"), ("rca", "root")):
            one = net(changed, obs, clock, channels, rows, tasks=task)
            extras = {"root_rounds", "root_round_scores", "root_scores", "root_first_logits", "patch_valid"} if task == "rca" else set()
            assert set(one) == {prefix+"_logits", prefix+"_valid"} | extras
            torch.testing.assert_close(one[prefix+"_logits"], both[prefix+"_logits"])
            assert not both[prefix+"_logits"][~one[prefix+"_valid"]].any()
        empty = net(x, obs & False, clock, channels, rows)
        assert all(not v.any() for v in empty.values())


def test_gain_detection_gradient_and_reconstruction_isolation():
    torch.manual_seed(17)
    net = SRSAACER(Gain.fixture()).double().eval()
    args = batch()
    choose = torch.zeros(2, 4, 33, dtype=torch.bool)
    choose[:, 0, 1] = True
    raw, reconstructed = [], []
    head = net.point_score[1].register_forward_hook(lambda _, args, z: raw.append(z.detach().flatten(1)))
    spy = net.reconstructor.register_forward_hook(lambda _, args, z: reconstructed.append(z.detach()))
    out = net(*args, reconstruction_mask=choose)
    head.remove()
    z, ok = out["anomaly_logits"], out["anomaly_valid"]
    torch.testing.assert_close(z[ok], torch.cat(raw, 1)[:, :z.shape[1]][ok], atol=0, rtol=0)
    labels = torch.rand_like(z)
    loss = F.binary_cross_entropy_with_logits(z[ok], labels[ok])
    gradients = torch.autograd.grad(loss, [z, *net.atf.raw.values(),
                                         *[p for k, p in net.atf.named_parameters() if ".proj." in k]])
    torch.testing.assert_close(gradients[0][ok], (z[ok].sigmoid()-labels[ok])/ok.sum())
    assert all(g.isfinite().all() and g.norm() > 0 for g in gradients[1:])
    changed = args[0].clone()
    changed[:, 8:16, 0] += 20.
    other = net(changed, *args[1:], reconstruction_mask=choose, reconstruction_only=True)
    spy.remove()
    assert set(other) == {"reconstruction_sse"}
    assert len(reconstructed) == 2
    torch.testing.assert_close(reconstructed[0], reconstructed[1], atol=0, rtol=0)
    assert other["reconstruction_sse"] > out["reconstruction_sse"]
    other["reconstruction_sse"].backward()
    assert all(p.grad is None for p in net.atf.parameters())


def test_gain_tiled_dual_view_gradient():
    torch.manual_seed(17)
    cfg = replace(Gain.fixture(), acer_backend="dense", checkpoint_blocks=False, checkpoint_decoder=False)
    direct = SRSAACER(cfg).double().train()
    tiled = SRSAACER(replace(cfg, acer_backend="tiled", checkpoint_blocks=True, checkpoint_decoder=True,
                              channel_chunk_size=2, source_chunk_size=9, time_chunk_size=13,
                              lme_receivers=2, lme_sources=3, lme_positions=11,
                              acer_channel_tile=2, acer_key_tile=13, acer_query_tile=15)).double().train()
    tiled.load_state_dict(direct.state_dict(), strict=True)
    data = batch()
    chosen = torch.zeros(2, 4, 33, dtype=torch.bool)
    chosen[:, 0, 1] = True

    def run(model, separate):
        x = data[0].clone().requires_grad_()
        if separate:
            out = model(x, *data[1:])
            out.update(model(x, *data[1:], reconstruction_mask=chosen, reconstruction_only=True))
        else:
            out = model(x, *data[1:], reconstruction_mask=chosen)
        loss = (out["anomaly_logits"].square().mean() + out["root_logits"].square().mean()
                + out["reconstruction_sse"]/16)
        loss.backward()
        return out, x.grad

    torch.testing.assert_close(run(direct, False), run(tiled, True), atol=2e-9, rtol=1e-7)
    for (name, p), (key, q) in zip(direct.named_parameters(), tiled.named_parameters(), strict=True):
        assert name == key and p.grad is not None and p.grad.isfinite().all(), name
        torch.testing.assert_close(p.grad, q.grad, atol=2e-9, rtol=1e-7, msg=name)


def test_gain_strict_export_and_score(tmp_path):
    torch.manual_seed(17)
    cfg = Gain.fixture()
    model = SRSAACER(cfg).eval()
    full = tmp_path / "full.pt"
    release = tmp_path / "release.pt"
    payload = dict(model_config=asdict(cfg), model=model.state_dict(),
                   contract=dict(model_config=asdict(cfg), loss_version=cfg.loss_version))
    torch.save(payload, full)
    source = Predictor(full, "cpu")
    x = np.random.default_rng(17).normal(size=(47, 4)).astype("float32")
    x[:, 3] = np.nan
    x[11] = np.nan
    score, counts = source.outer_scores(x)
    with pytest.raises(ValueError, match="six external grids"):
        source.outer_scores(x, grid="native")
    roots = source.root(x, np.arange(len(x)), 6, 43)
    assert roots[2] == 1 and roots[0][-1] == 0
    for task in ("both", "tsad"):
        export_checkpoint(full, release, tasks=task)
        target = Predictor(release, "cpu", weights_only=True)
        assert not target.model.config.aux_reconstruction
        assert not any(k.startswith(("coarse.", "reconstructor.")) for k in target.model.state_dict())
        values, hits = target.outer_scores(x)
        np.testing.assert_array_equal(values, score)
        np.testing.assert_array_equal(hits, counts)
        assert values[11] == hits[11] == 0
        if task == "both":
            np.testing.assert_array_equal(target.root(x, np.arange(len(x)), 6, 43)[0], roots[0])
        else:
            with pytest.raises(ValueError, match="TSAD-only"):
                target.root(x, np.arange(len(x)), 6, 43)
        with pytest.raises(ValueError, match="Reconstruction"):
            target.model(*batch(), reconstruction_mask=torch.zeros(2,4,33,dtype=torch.bool), tasks=task)
    payload["contract"]["loss_version"] = "v1"
    torch.save(payload, full)
    with pytest.raises(ValueError, match="training contract"):
        Predictor(full, "cpu")


def test_gain_diagnostics():
    from shifted_attention.evaluation.gain_diagnostics import (
        inspect_window, inspect_file, point_gradient_norms, event_coverage,
    )
    from shifted_attention.evaluation.softplus import SixScaleSoftplus
    net = SRSAACER(Gain.fixture()).double().eval()
    args = [item[:1] for item in batch()]
    out = net(*args)
    report = inspect_window(net, *args, window_id=17, external_grid=2, detail=True)
    assert report["external_grid"] == 2 and len(report["atf"]) == 14
    assert report["valid_channels"] == report["covered_candidates"] == 4
    torch.testing.assert_close(report["fine_logits"], out["anomaly_logits"])
    torch.testing.assert_close(report["root_logits"], out["root_logits"])
    assert all(0 <= e["gate_sum"] <= e["available"] for e in report["atf"])
    cut = inspect_window(net, *args, window_id=17, remove_edge=(2, 1, "time", 32))
    [gate] = [e for e in cut["atf"] if e["stream"] == "time" and e["source"] == 32]
    assert gate["gate_sum"] == gate["available"] == 0 and gate["conditional_mean"] is None
    assert "fine_logits" not in cut
    net.requires_grad_(False)
    grad = point_gradient_norms(net, *args, labels=torch.zeros_like(args[2]), known=args[4])
    assert grad["points"] == report["valid_points"]
    assert set(grad["norms"]) == {1, 8, 32}
    assert all(v > 0 for v in grad["norms"].values())
    assert all(p.grad is None for p in net.parameters())
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in net.modules())
    x = args[0][0].numpy().astype("float32")
    net.float()
    file = inspect_file(net, x, detail=True)
    assert len(file["grids"]) == 6
    np.testing.assert_array_equal(file["scores"], SixScaleSoftplus(net).decision_function(x))
    y = np.zeros(300, dtype=int)
    y[:3] = y[7:23] = y[31:] = 1
    z = y.astype(float)
    z[11:19] = 0.
    result = event_coverage(z, y, detail=True)
    assert result["fpr"] == 0. and result["groups"]["all"]["full"]["events"] == 3
    assert result["groups"]["1-8"]["start"]["point_mean"] is None
    assert result["groups"]["9-256"]["middle"]["event_mean"] == 0
    assert result["groups"][">256"]["middle"]["event_mean"] == 1
    assert result["events"][-1]["end_exclusive"] == 300
    assert event_coverage([1.], [1])["fpr"] is None
