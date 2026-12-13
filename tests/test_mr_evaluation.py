"""Offline evaluation contract for TRACE, Multi-resolution TRACE and strict exports."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from shifted_attention.config import MultiResolutionConfig, TraceConfig
from shifted_attention.model import SRSAACER
from shifted_attention.evaluation import tsad, tsb_grid
from shifted_attention.evaluation.inference import Predictor, export_checkpoint, starts
from shifted_attention.evaluation.softplus import SixScaleSoftplus, GRIDS, block_view, normalize_window


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def probe(x):
    return x.sum(-1) * .3 + x[:, 0, 0, None] - .7


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = TraceConfig.fixture()
        self.windows = []

    def forward(self, x, seen, clock, active, *, tasks):
        assert tasks == "tsad"
        assert torch.equal(clock[0], torch.arange(x.shape[1], dtype=torch.float64))
        assert active.all()
        self.windows.append(tuple(x.shape))
        return dict(anomaly_logits=probe(x), anomaly_valid=seen.any(2))


def reference(x, scales):
    """Scalar reference uses explicit-block loops, per-window quantiles and logit stitching."""
    n = len(x)
    total = np.zeros(n)
    for r in scales:
        blocks = [x[i:i+r] for i in range(0, n, r)]
        u = np.array([i*r + (len(b)-1)/2 for i,b in enumerate(blocks)])
        with np.errstate(invalid="ignore", divide="ignore"):
            grid = np.array([np.nansum(b, axis=0, dtype="float64") / np.isfinite(b).sum(0)
                             for b in blocks], dtype="float32")
        final = max(0,len(grid)-2048)
        sums = np.zeros(len(grid))
        counts = np.zeros(len(grid),dtype=int)
        for first in sorted(set(range(0,final+1,512)) | {final}):
            window = grid[first:first+2048]
            keep = np.isfinite(window)
            v = np.zeros_like(window)
            for c in range(v.shape[1]):
                y = window[keep[:,c],c]
                if y.size > 0:
                    q,m,t = np.quantile(y,[.25,.5,.75])
                    scale = max(.001,(t-q)/1.349) if t-q>=.001 else 1.
                    v[keep[:,c],c] = np.clip((y-np.float32(m))/np.float32(scale), -30, 30)
            logits = probe(torch.from_numpy(v[None]))[0].numpy()
            counts[first:first+len(logits)] += keep.any(1)
            sums[first:first+len(logits)] += np.where(keep.any(1), logits, 0)
        if r==1:
            hits = counts
        interp = np.interp(np.arange(n),u,sums / np.maximum(counts,1))
        total += np.logaddexp(0.,interp)
    return np.where(hits>0,total/len(scales),0.), hits


@pytest.mark.parametrize("length", [1,7,257,2048,2049,4567])
@pytest.mark.parametrize("grid", ["six","native"])
def test_outer_grid_exactness(length,grid):
    model = Probe().eval()
    x = np.random.default_rng(17).normal(size=(length,4)).astype("float32")
    if length % 2:
        x[::27,0] = np.nan
        x[2:44,:] = np.nan
    actual, hits = SixScaleSoftplus(model,grid=grid).score_with_coverage(x)
    expected, counts = reference(x, GRIDS[grid])
    assert actual.dtype==np.float64
    np.testing.assert_array_equal(hits,counts)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
    assert len(model.windows) == sum(len(starts((length+r-1)//r,2048,512)) for r in GRIDS[grid])


def test_context_example_and_tail():
    x = np.arange(65536, dtype=np.float32)[:,None]
    model = Probe().eval()
    result = SixScaleSoftplus(model).decision_function(x)
    assert np.isfinite(result).all()
    assert len(model.windows) == 234
    assert [len(starts(len(x)//r,2048,512)) for r in GRIDS["six"]] == [125,61,29,13,5,1]
    view, centers = block_view(x[:35], 8)
    np.testing.assert_array_equal(centers,[3.5,11.5,19.5,27.5,33])
    np.testing.assert_array_equal(view[:,0],centers)
    values, ok = normalize_window(np.full((4,3),np.nan,dtype=np.float32))
    assert not values.any() and not ok.any()


@pytest.mark.parametrize("cfg", [TraceConfig.fixture(), MultiResolutionConfig.fixture()])
def test_strict_exports_and_root(tmp_path,cfg):
    torch.manual_seed(17)
    model = SRSAACER(cfg).eval()
    ckpt = tmp_path/"full.pt"
    x = np.random.default_rng(17).normal(size=(27,3)).astype("float32")
    x[:,2] = np.nan
    torch.save(dict(model_config=asdict(cfg),model=model.state_dict(),
                    contract=dict(model_config=asdict(cfg))),ckpt)
    pred = Predictor(ckpt, "cpu")
    old = pred.outer_scores(x)
    root, seen, n = pred.root(x,np.arange(len(x)),3,25)
    assert n==1 and seen.tolist()==[True,True,False] and root[2]==0.
    release = tmp_path/"release.pt"
    for tasks in ("both","tsad"):
        export_checkpoint(ckpt,release,tasks)
        payload = torch.load(release,weights_only=True)
        assert not any(k=="mask_embedding" or k.startswith("reconstructor.") for k in payload["model"])
        assert any(k.startswith("acer_") for k in payload["model"]) == (tasks=="both")
        exported = Predictor(release,"cpu",weights_only=True)
        z,h = exported.outer_scores(x)
        np.testing.assert_array_equal(old[0],z)
        np.testing.assert_array_equal(old[1],h)
        if tasks=="both":
            np.testing.assert_array_equal(exported.root(x,np.arange(len(x)),3,25)[0],root)
        else:
            with pytest.raises(ValueError,match="TSAD-only"):
                exported.root(x,np.arange(len(x)),3,25)
        del payload["model"]["unpatch.weight"]
        torch.save(payload,release)
        with pytest.raises(RuntimeError,match="Missing key"):
            Predictor(release,"cpu",weights_only=True)
    if isinstance(cfg, MultiResolutionConfig):
        torch.save(dict(model_config=asdict(cfg),model=model.state_dict(),
                        contract=dict(model_config={**asdict(cfg), "fusion_mode":"common"})),ckpt)
        with pytest.raises(ValueError,match="training contract"):
            Predictor(ckpt,"cpu")


def test_label_free_pass_grid_cache_and_official_period(tmp_path,monkeypatch):
    path = tmp_path/"232_Source_id_11_tr_999999_1st_123.csv"
    path.write_text("X,Label,Y\n1.0000000002,0,4\n2,1,\n2.1,1,8\n1,1,0\n", encoding="utf8")
    ckpt = tmp_path/"model.pt"
    cfg = MultiResolutionConfig.fixture()
    model = SRSAACER(cfg)
    torch.save(dict(model_config=asdict(cfg),model=model.state_dict()),ckpt)
    def inventory(base,split,paper):
        assert split=="M" and not paper
        return [path]
    monkeypatch.setattr(tsb_grid,"inventory",inventory)
    calls = []
    def outer(self,x,grid):
        calls.append(grid)
        np.testing.assert_array_equal(x,np.asarray([[1,4],[2.1,8],[1,0]],dtype="float32"))
        return np.array([.2,.8,.7]),np.ones(3,dtype=int)
    monkeypatch.setattr(Predictor,"outer_scores",outer)
    out = tmp_path/"results"
    args = SimpleNamespace(data=tmp_path,output=out,action="tsb",predictor="srsa",checkpoint=ckpt,
                           device="cpu",split=None,outer_grid="auto",stride=None,width=None,predict_only=True)
    tsad.run(args)
    tsad.run(args)
    assert calls==["six"]
    with np.load(out/"M"/(path.stem+".npz")) as f:
        assert "label" not in f
        np.testing.assert_array_equal(f["source_rows"],[0,2,3])
    def period(first, rank):
        assert rank==1 and first.shape==(3,1) and first.dtype==np.float64 and first[0,0]==1.0000000002
        return 7
    def compute(y,s,sw):
        assert sw==7
        np.testing.assert_array_equal(y,[0,1,1])
        np.testing.assert_array_equal(s,[.2,.8,.7])
        return dict.fromkeys(tsad.TSB_METRICS,.4)
    monkeypatch.setattr(tsb_grid,"backend",lambda *a:(period,compute))
    tsb_grid.evaluate(tmp_path,out)
    summary = json.loads((out/"summary.json").read_text())
    assert summary["file_macro_percent"]["M"]["VUS-PR"]==40.
    assert summary["identity"]["outer_scales"]==[1,2,4,8,16,32]
    args.outer_grid="native"
    tsad.run(args)
    assert calls==["six","native"]
    path.write_text(path.read_text().replace(",1,",",0,"),encoding="utf8")
    with pytest.raises(ValueError,match="identity mismatch"):
        tsb_grid.evaluate(tmp_path,out)
    tsad.run(args)
    with pytest.raises(ValueError,match="two binary classes"):
        tsb_grid.evaluate(tmp_path,out)
    args.stride=1024
    with pytest.raises(ValueError,match="stride=512"):
        tsad.run(args)
