"""Reference-authority boundaries, event scores and tie audit for Appendix E.1."""
import itertools

import numpy as np
import pytest
import torch

from shifted_attention.config import JointConfig
from shifted_attention.evaluation.joint_event import localize, random_tie_metrics
from shifted_attention.model import SRSAACER


class Recorder(torch.nn.Module):
    """A deterministic probability output with sensors missing in different windows."""
    def __init__(self):
        super().__init__()
        self.config = JointConfig.fixture()
        self.bias = torch.nn.Parameter(torch.zeros(()))
        self.calls = []

    def forward(self, x, seen, time, channels, *, tasks, view):
        assert tasks == "rca" and time[0, 0] == 0 and channels.all()
        self.calls.append((x, view.get("reference")))
        return {"root_prob": torch.where(seen, x, 0.).amax(1), "root_valid": seen.any(1)}


def test_prefix_boundaries_coverage_max_and_absent_sensor():
    net = Recorder().eval()
    x = torch.zeros(1500, 4, dtype=torch.double)
    x[:, 0] = torch.arange(1500) / 1500
    x[600:1250, 1:] = torch.nan
    x[600, 1] = .8
    x[1249, 2] = .7
    score, ok, info = localize(net, x, 600, 1250, return_info=True)
    assert info["windows"] == [[600,1112], [728,1240], [738,1250]]
    assert info["reference_rows"] == [88,600] and info["source"] == "prefix"
    for (left, right), (v, r) in zip(info["windows"], net.calls):
        torch.testing.assert_close(v[0], x[left:right], equal_nan=True)
        torch.testing.assert_close(r[0], x[88:600])
    assert ok.tolist() == [True, True, True, False]
    assert info["missing_channels"] == [3]
    torch.testing.assert_close(score, torch.tensor([x[1249, 0],.8,.7,0.], dtype=score.dtype))


def test_refuses_future_and_wrong_order():
    net = Recorder().eval()
    x = np.ones((90, 3))
    kwargs = dict(reference=x[:10], reference_start=21, reference_stop=31)
    with pytest.raises(ValueError, match="Overlapping"):
        localize(net, x, 30, 35, **kwargs)
    kwargs.update(reference_start=-10, reference_stop=0)
    with pytest.raises(ValueError, match="order"):
        localize(net, x, 30, 35, **kwargs, channel_order="abc", reference_order="acb")
    with pytest.raises(ValueError, match="strict"):
        localize(net, x, 30, 35, allow_reference=False, **kwargs)
    with pytest.raises(ValueError, match="audited"):
        localize(net, x, 30, 35, reference=x[:10])
    assert not net.calls
    mask = np.ones((10,3), dtype=bool)
    mask[:, 2] = False
    _, _, info = localize(net, x, 30, 35, **kwargs, reference_observed=mask, return_info=True)
    assert info["constant_scale_fallbacks"] == 2
    assert info["self_normalized_fraction"] == pytest.approx(1/3)


def test_single_point_input_degeneracy_and_affine_equivariance():
    torch.manual_seed(715)
    net = SRSAACER(JointConfig.fixture()).double().eval()
    x = torch.tensor([[1., 3., -5.], [1., 3., -5.], [2., 3., -8.]], dtype=torch.double)
    s, ok, info = localize(net, x, 2, 3, allow_reference=False, return_info=True)
    assert ok.all() and info["equivalence_classes"] == [[0,1,2]]
    torch.testing.assert_close(s, s[0].expand_as(s), atol=1e-9, rtol=0)
    score, _, info = localize(net, x, 2, 3, return_info=True)
    assert info["equivalence_classes"] == [[0],[1],[2]]
    changed = x*torch.tensor([1e-8, 3., 9e8])+torch.tensor([1., 5., 6.])
    s2, ok2 = localize(net, changed, 2, 3)
    torch.testing.assert_close(score, s2, atol=1e-9, rtol=0)
    assert ok2.all()


def test_uniform_tie_reference_against_exhaustive_permutations():
    scores = [1., .9, .9, .9, .5]
    positives = [False, False, True, True, True]
    stat = random_tie_metrics(scores, positives)
    tied = list(itertools.permutations((1,2,3)))
    order = [[0, *p, 4] for p in tied]
    y = np.array(positives)[order]
    assert stat["MRR"] == pytest.approx((1/(1+y.argmax(1))).mean())
    assert stat["Hit@1"] == 0.
    assert stat["Recall@3"] == pytest.approx(y[:, :3].sum(1).mean()/3)


def test_ledger_splits_authorities_and_keeps_unscored_target(tmp_path):
    from shifted_attention.evaluation.assets import digest
    from shifted_attention.evaluation.rca import score_record
    from types import SimpleNamespace
    model = SimpleNamespace(model=Recorder().eval())
    x = np.full((5,3), .25)
    x[3,1] = np.nan
    path = tmp_path / "record.npz"
    names = list("abc")
    np.savez(path, x=x, time=np.arange(len(x)), columns=names, reference=x[:1])
    rec = dict(columns=names, sha256=digest(path), file=path.name, release="release", id="id",
               dataset="toy", group="group", truth_unit="channels", candidate_ids=names,
               events=[dict(id="event", start=3, stop=4, status="eligible", targets=["b"])])
    rows, _ = score_record(model, tmp_path, rec, None)
    assert [r["mode"] for r in rows] == ["given-event", "given-event-no-reference"]
    assert all(not r["evidence"][1] and r["metrics"]["MRR"] == pytest.approx(1/3) for r in rows)
    assert rows[0]["input_audit"]["reference_rejected"].startswith("unverified")
    assert rows[1]["input_audit"]["source"] == "disabled"
    rec.update(reference_independent=True)
    rows, _ = score_record(model, tmp_path, rec, None)
    assert rows[0]["input_audit"]["reference_rows"] == [-1, 0]
