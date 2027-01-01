"""Unit changes, masked-view isolation and exact deployment contracts for TRACE."""
from dataclasses import asdict

import numpy as np
import pytest
import torch

from shifted_attention import GainMultiResolutionConfig, SRSAACER
from shifted_attention.evaluation import _mr_trace as compact
from shifted_attention.evaluation._mr_trace_support import support_scores
from shifted_attention.evaluation._mr_trace_weights import load_weights, release_config
from shifted_attention.evaluation.inference import EXPORT_FORMAT, Predictor
from shifted_attention.trace_normalization import normalize, numpy_normalize, masked_view, reconstruction_count


def test_visible_native_scale_and_missing_data():
    x = torch.zeros(1, 4, 100, dtype=torch.double)
    x[0, 0, 3] = 1.e-21
    x[0, 1] = torch.arange(100)
    x[0, 2] = -1.e4
    x[0, 3] = 1.e25
    seen = torch.ones_like(x, dtype=torch.bool)
    z = normalize(x, seen)
    assert z[0, 0, 3] == 30  # One outlier: 4 sqrt(100), then clip.
    assert z[0, 1, -1] == pytest.approx(1.349)
    assert not z[0, 2:].any()
    reference = numpy_normalize(x.transpose(1, 2).numpy())
    np.testing.assert_array_equal(z.transpose(1, 2).numpy(), reference)
    seen[0, 3] = False
    seen[0, 0, 9:] = False
    seen[0, 1, ::3] = False
    x = x.masked_fill(~seen, torch.nan).requires_grad_()
    result = normalize(x, seen, dtype=torch.double)
    assert result[0, 0, 3].item() == pytest.approx(12.)
    assert torch.isfinite(result).all()
    assert not result[~seen].any()
    result.square().sum().backward()
    assert torch.isfinite(x.grad).all()


def test_reconstruction_visible_units_and_count():
    x = torch.arange(19, dtype=torch.double).expand(2, 4, -1).clone()
    x[:, 1, :16] = 2.
    selected = torch.zeros(2, 4, 3, dtype=torch.bool)
    selected[:, :, 2] = True
    obs = torch.ones_like(x, dtype=torch.bool)
    obs[0, 2, 16:] = False
    channels = torch.tensor([[1,1,1,0],[1,1,0,0]], dtype=torch.bool)
    rows = torch.ones((2, 19), dtype=torch.bool)
    rows[1, -1] = False
    seen = obs & rows[:, None] & channels[:, :, None]
    inputs, y, keep = masked_view(x, seen, selected, 8)
    batch = dict(values=x.transpose(1,2), observed=obs.transpose(1,2), channel_valid=channels, row_valid=rows)
    assert reconstruction_count(batch, selected, 8).item() == keep.sum().item() == 5
    assert not keep[:, 1:].any()
    assert not inputs[..., 16:].any()
    assert y[0, 16, 0] == pytest.approx((16.-7.5)*1.349/7.5)
    x[..., 16:] += 1.e4
    new_inputs, new_y, new_keep = masked_view(x, seen, selected, 8)
    torch.testing.assert_close(inputs, new_inputs, rtol=0., atol=0.)
    assert new_y[0, 16, 0] == 30
    assert torch.equal(keep, new_keep)


def test_affine_invariance_joint_gradients_and_diagnostic():
    torch.manual_seed(1234)
    net = SRSAACER(GainMultiResolutionConfig.fixture()).double().eval()
    x = torch.randn(1, 69, 3, dtype=torch.double)
    x[:, :, 1] = 0.
    x[:, 49, 1] = 2.
    seen = torch.rand_like(x) > .1
    t = torch.arange(69)[None].double()
    ch = torch.ones((1, 3), dtype=torch.bool)
    selected = torch.zeros(1, 3, 9, dtype=torch.bool)
    selected[:, :, 2] = True
    units = torch.tensor([1.e-12, 1.e9, 137.], dtype=torch.double)
    shifted = (x + torch.tensor([100., 13., -7.])) * units
    def run(y):
        result = net(y, seen, t, ch, reconstruction_mask=selected)
        terms = [result[k] for k in ("root_logits", "root_first_logits", "anomaly_logits", "reconstruction_sse")]
        loss = sum(a.square().sum() for a in terms)
        gradients = torch.autograd.grad(loss, (net.tokenizer.skip.weight, net.root_theta, net.root_bias))
        return [*terms, *gradients]
    for left, right in zip(run(x), run(shifted)):
        assert torch.isfinite(left).all()
        torch.testing.assert_close(left, right, atol=1.e-9, rtol=1.e-8)
    with pytest.raises(ValueError, match="full-window"):
        net(x, seen, t, ch, tasks="rca", root_span=(0, 1))


def test_support_signal_units():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(436, 3))
    x[:, 1] = 2.
    y = rng.normal(size=len(x))
    old = support_scores(x, y)
    new = support_scores((x + 2.) * np.array([1.e8, 0.2, 1.e-12]), y)
    np.testing.assert_allclose(old, new, atol=1.e-7)


def test_no_bare_legacy_checkpoint(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"root_bias": torch.tensor(0.)}, path)
    assert release_config(path) is None
    with pytest.raises(ValueError, match="production TRACE"):
        load_weights(path)
    with pytest.raises(ValueError, match="model_config"):
        Predictor(path, "cpu", weights_only=True)


@torch.inference_mode()
def test_compact_matches_joint_multirate_detector(tmp_path):
    torch.manual_seed(17)
    cfg = GainMultiResolutionConfig(aux_reconstruction=False)
    model = SRSAACER(cfg).eval()
    path = tmp_path / "trace.pt"
    torch.save(dict(export_format=EXPORT_FORMAT, tasks="both", model_config=asdict(cfg),
                    model=model.state_dict(), parameter_count=sum(p.numel() for p in model.parameters())), path)
    assert release_config(path) == cfg
    weights = load_weights(path)
    for channels in [1, 3]:
        x = torch.randn(1, 33, channels, dtype=torch.double)
        x[..., 0] = 0.
        x[:, 5, 0] = 1.e-15
        dense = compact.build_model(weights, univariate=channels == 1)
        seen = torch.ones_like(x, dtype=torch.bool)
        y = model(x, seen, torch.arange(33)[None].double(), seen[:, 0], tasks="tsad")
        torch.testing.assert_close(compact.window_logits(dense, x), y["anomaly_logits"], atol=4e-6, rtol=2e-5)
