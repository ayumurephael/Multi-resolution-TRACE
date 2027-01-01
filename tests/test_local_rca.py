"""Local RCA uses the same evidence and competes over the same receivers as full RCA."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
import torch

from shifted_attention import GainMultiResolutionConfig, SRSAACER
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.evaluation.rca import score_record


def model(backend="dense", **kwargs):
    torch.manual_seed(17)
    config = replace(GainMultiResolutionConfig.fixture(), acer_backend=backend,
                     acer_key_tile=4, acer_query_tile=5, acer_channel_tile=2, **kwargs)
    net = SRSAACER(config).eval()
    with torch.no_grad():
        net.acer_lag.normal_(std=.25)
    return net


def predictor():
    p = Predictor.__new__(Predictor)
    p.model = model()
    p.is_mr = p.is_acer = p.is_trace = True
    p.tsad_only = p.use_bfloat16 = False
    p.device = torch.device("cpu")
    return p


@pytest.mark.parametrize("backend", ["dense", "tiled"])
def test_local_rounds_keep_full_keys_and_absolute_lag(backend, monkeypatch):
    from shifted_attention import acer_slot
    m = model(backend).double()
    h = torch.randn(2, 5, 19, m.config.final_width, dtype=torch.double, requires_grad=True)
    e = torch.randn(2, 19, m.config.final_width, dtype=torch.double, requires_grad=True)
    ok = torch.rand(2, 5, 19) > .15
    ok[1] = False
    ok[0, :, 5] = False
    whole = m.local_root_rounds(h, e, ok, 0, 19)
    last = m.root_from_evidence(h, e, ok, return_blocks=True)[-1]
    torch.testing.assert_close(whole[:, -1], last)
    observed = []
    original = acer_slot.slot_attention

    def check(q, k, v, rx, ev, lag, **kwargs):
        observed.append((kwargs["query_start"], q.size(3), q.size(2), k.size(2)))
        return original(q, k, v, rx, ev, lag, **kwargs)

    monkeypatch.setattr(acer_slot, "slot_attention", check)
    local = m.local_root_rounds(h, e, ok, 3, 15)
    assert observed == [(3, 5, 5, 19)] * 2 + [(8, 5, 5, 19)] * 2 + [(13, 2, 5, 19)] * 2
    assert local.shape == (2, 2, 5, 12)
    ref = whole[..., 3:15]
    torch.testing.assert_close(local, ref)
    assert not local[1].count_nonzero()
    assert not local[0, :, :, 2].count_nonzero()
    signal = torch.randn_like(ref)
    params = (h, e, m.acer_q.weight, m.acer_k.weight, m.acer_lag, m.gru_cell.weight_hh)
    local_grad = torch.autograd.grad(local, params, signal)
    full_grad = torch.autograd.grad(ref, params, signal)
    for a, b in zip(local_grad, full_grad):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)
    assert not local_grad[0][:, :, :3].count_nonzero()
    assert local_grad[1][:, :3].abs().max() > 0
    for bounds in [(-1, 2), (1, 1), (0, 20)]:
        with pytest.raises(ValueError, match="range"):
            m.local_root_rounds(h, e, ok, *bounds)


@pytest.mark.parametrize("a,b", [(3, 6), (119, 224), (300, 590)])
def test_event_ranking_uses_entire_window(a, b):
    p = predictor()
    h = min(256, a, b - a)
    t = np.arange(600, dtype=float)
    x = np.random.default_rng(23).normal(size=(600, 4))
    x[:, 1] = np.nan
    score, valid, n = p.root_ranking(x, t, a, b, equal_context=True)
    assert n == 1 and valid.tolist() == [True, False, True, True]
    out = p.window(x[a-h:a+h], t[a-h:a+h], None, tasks="rca")
    np.testing.assert_array_equal(score, out["root_scores"])


def test_fault_only_peaks_before_blending():
    p = predictor()
    t = np.arange(1024)
    x = np.random.default_rng(23).normal(size=(1024, 4))
    rounds = np.array([[[1., -5., 1., 0.], [-3., -2., 0., 6.]],
                       [[0., -6., 4., 0.], [4., -9., 0., 0.]]])
    def predict(series, time, stats, tasks):
        return dict(root_round_scores=rounds[int(time[0] > 0)], root_valid=np.array([1,1,1,0], bool))
    p.window = predict
    score, valid, n = p.root_ranking(x, t, 0, 1024)
    assert n == 5 and valid.tolist() == [True,True,True,False]
    np.testing.assert_array_equal(score, [2.5, -3.5, 2., 0.])


def test_invalid_local_protocol():
    p = predictor()
    x = np.ones((128, 2), dtype="f")
    t = np.arange(128)
    with pytest.raises(ValueError, match="prehistory"):
        p.root_ranking(x, t, 0, 64, equal_context=True)
    with pytest.raises(ValueError, match="full-window"):
        p.root_local(x, t, 64, 128)
    p.tsad_only = True
    with pytest.raises(ValueError, match="joint"):
        p.root_ranking(x, t, 64, 128)


def test_ledger_distinguishes_ranking_from_probabilities(tmp_path):
    x = np.random.default_rng(1).normal(size=(200, 3)).astype("f")
    columns = ["a", "b", "c"]
    path = tmp_path / "record.npz"
    np.savez(path, x=x, time=np.arange(len(x)), columns=columns, reference=x[:10])
    rec = dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
               columns=columns, dataset="example", release="v", id="x", group="run",
               truth_unit="channel", candidate_ids=columns,
               events=[dict(id="event", start=80, stop=160, status="eligible", targets=["a"])])
    p = predictor()
    rows, alarm = score_record(p, tmp_path, rec, None, root_readout="equal-context")
    assert alarm is None
    assert rows[0]["score_type"] == "ranking" and "max_probability" not in rows[0]
    assert rows[0]["input_span"] == [0, 160]
    assert "metrics" in rows[0]
    with pytest.raises(ValueError, match="given events"):
        score_record(p, tmp_path, rec, .5, root_readout="equal-context")
