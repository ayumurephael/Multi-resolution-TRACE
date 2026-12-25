"""Heterogeneous validation must preserve the dev set, tiles and global AP."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pytest
import torch

from shifted_attention import joint_validation as jv, occupancy
from shifted_attention.config import JointConfig
from shifted_attention.joint_data.protocol import LENGTHS, WIDTHS


BUDGETS = (12, 6, 2, 2, 1, 0)


@pytest.mark.parametrize("stage", ["root", "point"])
def test_partition_by_cap_and_legacy_stripes(stage):
    lengths = LENGTHS if stage == "point" else (256, 511, 1024, 2048, 4096, 8192)
    # The real index stores narrow integers. Products must never wrap at 65536.
    t, n = np.array([(t, n) for t in lengths for n in WIDTHS] * 40, dtype=np.uint32).T
    n = n.astype(np.uint8)
    order = np.random.default_rng(17).permutation(len(t))
    parts = []
    for r, b in enumerate(BUDGETS):
        ids = jv._part(order, n, t, r, 6, BUDGETS, stage=stage)
        assert len(ids)
        parts.append(ids)
        np.testing.assert_array_equal(jv._part(order, n, t, r, 6, (6,) * 6, stage=stage),
                                      jv._part(order, n, t, r, 6))
        if b < 6:
            limit = 32768 if b <= 1 else 131072
            grid = t[ids] if stage == "root" else np.minimum(t[ids], 2048)
            assert (grid * n[ids] <= limit).all()
            assert (t[ids] * n[ids] <= limit * 32).all()
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.sort(order))
    with pytest.raises(ValueError, match="No rank"):
        jv._part(order, n, t, 0, 6, (2,) * 6, stage=stage)
    for bad in [(6,) * 5, (6.0,) * 6, (True,) * 6, (-1,) * 6]:
        with pytest.raises(ValueError, match="six"):
            jv._part(order, n, t, 0, 6, bad, stage=stage)


class _Data:
    table = np.array([(490 + i % 16, 16, 1) for i in range(44)] + [(2048, 32, 1), (1025, 128, 1)],
                     dtype=[("t","i8"), ("n","i8"), ("mode","i8")])
    parents = np.array([(4097, 16)] * 7 + [(511, 4)] * 2,
                       dtype=[("T","i8"), ("N","i8")])
    order = np.arange(len(table))

    def __getitem__(self, i):
        t, n, _ = map(int, self.table[i])
        x = torch.arange(n).double().repeat(t,1)
        known = torch.ones(n, dtype=torch.bool)
        return dict(values=x, observed=torch.isfinite(x), time=torch.arange(t).double(),
                    channel_valid=known, E=known, R_known=known, R=x[0] == i % n)

    def parent(self, i):
        t,n = map(int, self.parents[i])
        clock = torch.arange(t).double()
        x = ((clock + i) % 11)[:,None].repeat(1,n)
        return dict(values=x, observed=torch.isfinite(x), time=clock,
                    channel_valid=torch.ones(n,dtype=torch.bool), Y=clock % 3 == 1, Y_known=clock % 5 != 0)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = JointConfig.fixture()
        occupancy.install(self)
        self.limit = None

    def forward(self, x, obs, clock, active, rows=None, tasks="rca", view=None):
        batch, t, n = x.shape
        d = view["rate"] if view is not None else 1
        if self.limit:
            assert batch * ((t + d - 1) // d) * n <= self.limit
            assert x.numel() <= self.limit * 32
        if tasks == "rca":
            return dict(root_prob=x[:,0] / n, root_valid=active)
        raw = x[:,::d,0]
        return dict(anomaly_raw=raw, anomaly_valid=torch.isfinite(raw),
                    rho=torch.ones_like(raw), span=torch.full_like(raw,t))


def test_full_score_and_known_points_with_bounded_window_batches():
    data, model = _Data(), _Model()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        ref = jv.validate(model, data, "cpu", folder)
        model.eval()
        for stage, run, order, n, t in (
            ("root", jv._root_part, data.order, data.table["n"], data.table["t"]),
            ("point", jv._point_part, np.arange(len(data.parents)), data.parents["N"], data.parents["T"])
        ):
            paths = [folder/f"part-{i}.npz" for i in range(6)]
            for i,b in enumerate(BUDGETS):
                ids = jv._part(order,n,t,i,6,BUDGETS,stage=stage)
                model.limit = None if b >= 6 else (131072 if b >= 2 else 32768)
                run(model,data,ids,torch.device("cpu"),paths[i],budget=b)
            for k,v in jv._merge(stage,paths,order).items():
                assert v == pytest.approx(ref[k],rel=0,abs=1e-14)


def test_pack_limits_include_padding_and_complete_parent_slices():
    ds = _Data()
    for b, cap in ((1,32768), (2,131072)):
        for _, batch in jv._root_inputs(ds,range(44),[0],budget=b):
            assert batch[0].numel() <= cap
        ds.parents = np.array([(16384,16)] * 9,dtype=ds.parents.dtype)
        for records in jv._parent_inputs(ds,range(9),budget=b):
            assert sum(x.numel() for x,_,_ in records) <= cap * 32
        assert jv._parent_window_batch(65536,16,b) == cap // (2048 * 16)
        with pytest.raises(ValueError,match="exceeds"):
            list(jv._root_inputs(ds,[45],[0],budget=b))
        ds.parents = np.array([(65536,128)],dtype=ds.parents.dtype)
        with pytest.raises(ValueError,match="exceeds"):
            list(jv._parent_inputs(ds,[0],budget=b))
