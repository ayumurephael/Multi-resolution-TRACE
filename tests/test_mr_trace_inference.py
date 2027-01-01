"""The public CLI and the TRACE scorer must agree with the cached-grid API."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from shifted_attention.config import GainMultiResolutionConfig
from shifted_attention.evaluation import mr_trace, tsb_grid
from shifted_attention.evaluation._mr_trace_grid import SCALES, block_view, fuse
from shifted_attention.evaluation._mr_trace_weights import load_weights
from shifted_attention.evaluation.softplus import SixScaleSoftplus


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = GainMultiResolutionConfig.fixture()
        self.p = torch.nn.Parameter(torch.zeros(1))


@pytest.mark.parametrize("n", [1, 523, 16501])
def test_end_to_end_grid_order(n):
    engine = SixScaleSoftplus(Probe().eval())
    x = np.random.default_rng(17).normal(size=(n, 2)).astype("float32")
    raw = {}
    queue = []
    for d in SCALES:
        signal, _ = block_view(x.astype(np.float64), d)
        raw[f"z{d}"] = signal[:, 0]
        queue.append(signal)

    def observe(series):
        np.testing.assert_array_equal(series, queue.pop(0))
        return series[:, 0].astype(np.float64), np.ones(len(series), dtype=np.int32)

    engine._view_logits = observe
    z, coverage = engine.score_with_coverage(x)
    assert not queue
    np.testing.assert_array_equal(z, fuse(raw, x))
    np.testing.assert_array_equal(coverage, np.ones(len(x)))


@pytest.mark.parametrize("x", [np.array([]), np.empty((3, 0)), [np.nan], [np.inf], np.zeros((2, 2, 2))])
def test_invalid_series_rejected_before_loading(x, monkeypatch):
    def unexpected(*args):
        pytest.fail("Unexpected checkpoint access")
    monkeypatch.setattr(mr_trace, "_load", unexpected)
    with pytest.raises(ValueError, match="finite"):
        mr_trace.score(x)


def test_tampered_release(tmp_path):
    file = tmp_path/"MR-TRACE-19k.pt"
    file.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="TRACE export"):
        load_weights(file)


def test_cache_records_zero_shot_protocol(tmp_path, monkeypatch):
    csv = tmp_path/"input.csv"
    pd.DataFrame({"sensor": np.arange(64), "Label": np.zeros(64)}).to_csv(csv, index=False)
    monkeypatch.setattr(tsb_grid, "inventory", lambda *args: [csv])
    calls = []

    def predict(x, grid):
        calls.append(grid)
        return x[:, 0].astype(np.float64), np.ones(len(x), dtype=int)

    predictor = SimpleNamespace(device=torch.device("cpu"), tsad_only=True, is_mr=True,
                                precision="fp32", model=Probe(), outer_scores=predict)
    args = SimpleNamespace(data=tmp_path, output=tmp_path/"out", width=None, stride=None,
                           split="M", checkpoint=csv, predict_only=True)
    for _ in range(2):
        tsb_grid.run_grid(args, predictor, "six")
        record = json.loads((args.output/"prediction-manifest.json").read_bytes())
        assert record["complete"]
        assert record["identity"]["model_name"] == "TRACE"
        assert record["identity"]["protocol_version"] == "trace-rca2-v3"
        assert record["identity"]["outer_scales"] == list(SCALES)
    assert calls == ["six"]
    with pytest.raises(ValueError, match="six external grids"):
        tsb_grid.run_grid(args, predictor, "native")


def test_release_cli_selects_detector_without_loading_joint_model(tmp_path, monkeypatch):
    from shifted_attention.evaluation import _mr_trace_weights, tsad

    path = tmp_path / "input.csv"
    x = np.arange(2449, dtype="float32")
    pd.DataFrame({"sensor": x, "Label": np.zeros(len(x))}).to_csv(path, index=False)
    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"test-only")
    monkeypatch.setattr(_mr_trace_weights, "release_config", lambda p: GainMultiResolutionConfig(aux_reconstruction=False))
    monkeypatch.setattr(tsb_grid, "inventory", lambda *args: [path])
    calls = []

    def detect(signal, *, device, checkpoint):
        calls.append(device)
        np.testing.assert_array_equal(signal, x[:, None])
        return x.astype(np.float64)

    def no_joint(*args, **kwargs):
        pytest.fail("TSAD should not instantiate the joint Predictor for release weights")

    monkeypatch.setattr(tsad, "Predictor", no_joint)
    monkeypatch.setattr(mr_trace, "score", detect)
    args = SimpleNamespace(data=tmp_path, output=tmp_path/"out", width=None, stride=None,
                           device="cpu", action="tsb", predictor="srsa", outer_grid="auto",
                           split="U", checkpoint=checkpoint, predict_only=True)
    tsad.run(args)
    tsad.run(args)
    assert calls == ["cpu"]
    record = json.loads((args.output / "prediction-manifest.json").read_bytes())
    assert record["identity"]["inference_path"] == "released-tsad"
    with np.load(args.output / "U/input.npz") as cached:
        np.testing.assert_array_equal(cached["score"], x)
        counts = np.ones(len(x), dtype=int)
        counts[len(x)-2048:2048] += 1
        np.testing.assert_array_equal(cached["valid_windows"], counts)
