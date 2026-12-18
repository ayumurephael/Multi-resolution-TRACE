"""The public CLI and the 19k scorer must agree with the cached-grid API."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from shifted_attention.config import GainMultiResolutionConfig
from shifted_attention.evaluation import tsb_grid
from shifted_attention.evaluation._mr_trace_grid import SCALES, block_view, fuse
from shifted_attention.evaluation._mr_trace_weights import load_weights
from shifted_attention.evaluation.softplus import SixScaleSoftplus


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = GainMultiResolutionConfig.fixture()
        self.p = torch.nn.Parameter(torch.zeros(1))


@pytest.mark.parametrize("mode", ["level", "dual"])
@pytest.mark.parametrize("width", [4, 12])
def test_end_to_end_grid_order(mode, width):
    model = Probe().eval()
    engine = SixScaleSoftplus(model, mode=mode, overlap=width)
    x = np.random.default_rng(17).normal(size=(523, 2)).astype("float32")
    raw, changes = {}, {}
    queue = []
    for d in SCALES:
        signal, _ = block_view(x, d)
        raw[f"z{d}"] = signal[:, 0]
        queue.append(signal)
        if mode == "dual":
            diff = np.diff(signal, axis=0)
            changes[f"z{d}"] = diff[:, 0]
            queue.append(diff)

    def observe(series):
        np.testing.assert_array_equal(series, queue.pop(0))
        return series[:, 0].astype(np.float64), np.ones(len(series), dtype=np.int32)

    engine._view_logits = observe
    z, coverage = engine.score_with_coverage(x)
    assert not queue
    np.testing.assert_array_equal(z, fuse(raw, changes or None, len(x), width))
    np.testing.assert_array_equal(coverage, np.ones(len(x)))


def test_no_empty_differences():
    engine = SixScaleSoftplus(Probe().eval(), mode="dual")
    with pytest.raises(ValueError, match="33"):
        engine.decision_function(np.zeros((32, 1)))


def test_tampered_release(tmp_path):
    file = tmp_path/"MR-TRACE-19k.pt"
    file.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        load_weights(file)


def test_cache_key_includes_path_and_overlap(tmp_path, monkeypatch):
    csv = tmp_path/"input.csv"
    pd.DataFrame({"sensor": np.arange(64), "Label": np.zeros(64)}).to_csv(csv, index=False)
    monkeypatch.setattr(tsb_grid, "inventory", lambda *args: [csv])
    calls = []

    def predict(x, grid, **kw):
        calls.append((grid, kw["mode"], kw["overlap"]))
        return x[:, 0].astype(np.float64), np.ones(len(x), dtype=int)

    predictor = SimpleNamespace(device=torch.device("cpu"), tsad_only=True, is_mr=True,
                                precision="fp32", model=Probe(), outer_scores=predict)
    args = SimpleNamespace(data=tmp_path, output=tmp_path/"out", width=None, stride=None,
                           split="M", checkpoint=csv, predict_only=True)
    for mode, overlap in [("level", 12), ("level", 12), ("dual", 12), ("dual", 4)]:
        args.mode, args.overlap = mode, overlap
        tsb_grid.run_grid(args, predictor, "six")
        record = json.loads((args.output/"prediction-manifest.json").read_bytes())
        assert record["complete"]
        assert record["identity"]["mode"] == mode
        assert record["identity"]["overlap"] == overlap
    assert calls == [("six", "level", 12), ("six", "dual", 12), ("six", "dual", 4)]
