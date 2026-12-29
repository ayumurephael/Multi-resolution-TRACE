"""Numerical and cache regression tests for immutable MR-TRACE inference."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shifted_attention.evaluation import mr_trace as api
from shifted_attention.evaluation import _mr_trace_support as support


def test_lru_enforces_count_and_bytes():
    plans = api._Executions()
    plans.limit, plans.budget = 2, 12
    for key, size in [(1, 6), (2, 5), (3, 7)]:
        plans._reserve(size)
        plans.graphs[key] = None, None, None, size
    assert list(plans.graphs) == [2, 3]
    plans._reserve(8)
    assert not plans.graphs
    for key in range(128):
        plans.discard(key)
    assert len(plans.disabled) == 96


def test_batch_retry_reuses_only_current_window():
    r = api._Reader.__new__(api._Reader)
    r.bf16 = True
    calls = []

    def predict(x, graph):
        calls.append(len(x))
        return x[:, :, 0] + (1 if len(x) > 1 else 0)

    r._predict = predict
    rng = np.random.default_rng(13)
    for _ in range(2):
        x = rng.normal(size=(3584, 1)).astype(np.float32)
        seen = r.view(x)
        r.bf16 = False
        expected = r.view(x)
        r.bf16 = True
        np.testing.assert_array_equal(seen, expected)
    assert calls == [4, 1, 2, 1, 1, 1, 1, 1, 1, 1] * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_replays_new_data_and_preserves_previous_host_result():
    r = SimpleNamespace(device=torch.device("cuda"), _call=lambda x: x * 3 + 1)
    plans = api._Executions()
    x = torch.arange(8, dtype=torch.float32)
    with torch.inference_mode():
        a = plans.forward(r, x, True)
        b = plans.forward(r, x + 1, True)
    np.testing.assert_array_equal(a, (x * 3 + 1).numpy())
    np.testing.assert_array_equal(b, (x * 3 + 4).numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length", [66, 115, 1513, 2049, 8201])
def test_hopper_support_matches_original_cuda(monkeypatch, length):
    if torch.cuda.get_device_capability()[0] != 9 or support.triton is None:
        pytest.skip("requires Hopper and Triton")
    rng = np.random.default_rng(length)
    x = rng.normal(size=(length, 5)).astype(np.float32)
    x[:, 1] = 0.0
    x[::3, 2] = 0.0
    y = rng.standard_normal(length)
    result = support.support_scores(x, y, device="cuda")
    monkeypatch.setattr(support, "triton", None)
    expected = support.support_scores(x, y, device="cuda")
    np.testing.assert_array_equal(result, expected)
