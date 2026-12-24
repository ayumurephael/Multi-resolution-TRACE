"""Independent oracles for physical grids, occupancy and raw-view masking."""
import math
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
import unittest

import numpy as np
import torch

from shifted_attention import occupancy as occ
from shifted_attention import raw_views as rv
from shifted_attention.config import JointConfig
from shifted_attention.evaluation.inference import export_checkpoint
from shifted_attention.evaluation.occupancy import detect, detect_batch, Predictor, validation_parent
from shifted_attention.model import SRSAACER
from shifted_attention.multiresolution import prepare


def random_data(T=129, N=4):
    gen = np.random.default_rng(3541)
    x = gen.integers(-8,8,(T,N)).astype("d")
    x[:,0] = 0.
    x[-1,0] = 1.
    x[:,1] = -3.
    obs = gen.random((T,N)) > .25
    obs[:,0] = True
    obs[:1,:] = False
    obs[:,3] = False
    return x, obs


def inputs(x, obs):
    return (torch.tensor(x)[None], torch.tensor(obs)[None], torch.arange(len(x))[None].double(),
            torch.ones(1,x.shape[-1],dtype=torch.bool), torch.ones(1,len(x),dtype=torch.bool))


def grid(x, obs, d):
    return rv.make_view(*prepare(*inputs(x,obs)), rate=d)


class Normalization(unittest.TestCase):
    def test_metadata_and_scale(self):
        x, obs = random_data()
        for d in rv.RATES:
            g = grid(x,obs,d)
            h = grid(x*np.array([2**-10,1,1024,.5])+np.array([64,-64,1,10]),obs,d)
            torch.testing.assert_close(g.x,h.x,atol=1e-12,rtol=1e-12)
            for s in rv.STRIDES:
                torch.testing.assert_close(g.metadata[s],h.metadata[s],atol=1e-12,rtol=1e-12)
                for p in range(g.metadata[s].shape[-2]):
                    j = 2
                    rows = slice(p*8*s*d,(p+1)*8*s*d)
                    values, seen = x[rows,j], obs[rows,j]
                    if not seen.any():
                        assert not g.metadata[s][0,j,p].any()
                        continue
                    v = values[seen]
                    total = np.sum((v-v.mean())**2)
                    btwn = 0.
                    for start in range(0,len(values),d):
                        cell = values[start:start+d][seen[start:start+d]]
                        if len(cell):
                            btwn += len(cell)*(cell.mean()-v.mean())**2
                    rho = btwn/total if total else 1.
                    expected = [math.log2(d)/5, math.log2(s)/5, len(v)/(8*s*d), rho]
                    np.testing.assert_allclose(g.metadata[s][0,j,p], expected,atol=2e-13)
            assert torch.all(g.x[:,1] == 0)
            assert torch.all(g.x[:,3] == 0)
            assert torch.all(g.x.isfinite())
            assert g.x[0,0,-1] > 0.
            np.testing.assert_allclose(g.time[0,-1].item(), np.mean(np.arange(len(x))[d*((len(x)-1)//d):]))
        x[10,1] = np.inf
        obs[10,1] = True
        with self.assertRaises(ValueError):
            grid(x,obs,1)

    def test_constant_reference(self):
        x = torch.tensor([[[4.,4.],[6.,6.],[0.,0.]]],dtype=torch.double)
        seen = torch.ones_like(x,dtype=torch.bool)
        ref = torch.zeros_like(x)+5
        mask = seen.clone()
        mask[:,2,:] = False
        actual = rv.normalize_reference(x,seen,ref,mask)
        torch.testing.assert_close(actual, torch.tensor([[[-4.,-4.],[4.,4.],[0.,0.]]],dtype=torch.double))

    def test_masked_prediction_has_no_target_access(self):
        torch.manual_seed(86)
        net = SRSAACER(JointConfig.fixture()).eval()
        x, obs = random_data()
        args = inputs(x,obs)
        mask = torch.zeros(1,4,17,dtype=torch.bool)
        mask[0,:,4] = True
        scores = []
        handle = net.reconstructor.register_forward_hook(lambda m,a,y: scores.append(y.detach().clone()))
        try:
            result = net(*args,mask,reconstruction_only=True)
            old = torch.cat(scores)
            scores.clear()
            other = x.copy()
            other[32:40,:] = -1e10
            new = net(*inputs(other,obs),mask,reconstruction_only=True)
            torch.testing.assert_close(old, torch.cat(scores), atol=0,rtol=0)
            assert result["reconstruction_sse"] != new["reconstruction_sse"]
            batch = dict(zip(("values","observed","time","channel_valid","row_valid"),args))
            assert result["reconstruction_count"] == rv.reconstruction_count(batch,mask)
            assert result["reconstruction_count"] == obs[32:40][:,[0,2]].sum()
            all_hidden = net(*args,torch.ones_like(mask),reconstruction_only=True)
            assert all_hidden["reconstruction_count"] == all_hidden["reconstruction_sse"] == 0
        finally:
            handle.remove()


class Projection(unittest.TestCase):
    def test_independent_encoder_packing(self):
        torch.manual_seed(17)
        net = SRSAACER(JointConfig.fixture()).train()
        with torch.no_grad():
            net.scale_meta.weight.normal_(std=.04)
        T,N = 267,4
        x = torch.randn(1,T,N,dtype=torch.double)
        obs = torch.rand_like(x) > .1
        time = torch.arange(T).double()[None]
        channels = torch.ones(1,N,dtype=torch.bool)
        rows = torch.ones(1,T,dtype=torch.bool)
        selected = torch.rand(1,N,(T+7)//8) > .75
        snapshots, calls = [], []
        hook = net.blocks[0].register_forward_pre_hook(
            lambda m,args: calls.append((args[2].clone(),args[3].clone())))
        try:
            for packed in (False,True):
                net.pack_encoders = packed
                net.zero_grad()
                calls.clear()
                out = net(x,obs,time,channels,rows,selected)
                assert len(calls) == (2 if packed else 4)
                if packed:
                    (q,k),(q8,k8) = calls
                    assert q.shape == (2,N,34) and q8.shape == (2,N,5)
                    assert torch.equal(q[0],q[1]) and torch.equal(k[0],q[0])
                    assert torch.equal(k[1:],q[1:] & ~selected)
                    assert not q8[1,:,2:].any() and not k8[1,:,2:].any()
                loss = (out["root_round_logits"].mean()+out["anomaly_logits"].mean()
                        +out["reconstruction_sse"]/out["reconstruction_count"])
                loss.backward()
                grad = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
                snapshots.append((out,grad))
            for key in ("root_round_logits","anomaly_logits","reconstruction_sse"):
                torch.testing.assert_close(snapshots[0][0][key],snapshots[1][0][key],atol=1e-5,rtol=1e-5)
            assert (snapshots[0][1]-snapshots[1][1]).norm() < 1e-5*snapshots[0][1].norm()
        finally:
            hook.remove()
        # The clean half may see perturbed targets, while the paired masked
        # features must remain identical through every shared encoder layer.
        prediction = []
        hook = net.reconstructor.register_forward_hook(lambda m,a,y: prediction.append(y.detach()))
        try:
            with torch.no_grad():
                net(x,obs,time,channels,rows,selected)
                first = torch.cat(prediction)
                prediction.clear()
                hidden = selected.repeat_interleave(8,-1)[...,:T].transpose(1,2)
                net(x.masked_fill(hidden,-1e9),obs,time,channels,rows,selected)
                torch.testing.assert_close(torch.cat(prediction),first,atol=0,rtol=0)
        finally:
            hook.remove()

    def test_implicit_gradient(self):
        torch.manual_seed(19)
        d = 4
        train = lambda *shape: torch.randn(*shape,dtype=torch.float64,requires_grad=True)
        x, coarse, theta = train(3,d), train(3,1), train(8)
        mask = torch.arange(d)[None] < torch.tensor([[4],[1],[0]])
        rho = torch.tensor([[.1],[.8],[0.]])
        L = torch.full((3,1),67)

        def invoke(x,c,t,**options):
            return occ.pair(x,c,rho,d,L,t,mask,**options)
        z,u,v,m,g = invoke(x,coarse,theta)
        direct = invoke(x,coarse,theta,readout="direct_mix")[0]
        target = m*mask.sum(1,keepdim=True)
        for logits in (z,direct):
            actual = (logits.sigmoid()*mask).sum(1,keepdim=True)
            torch.testing.assert_close(actual,target,atol=3e-11,rtol=0)
        assert (z[0]-u[0]).std() < 1e-12
        assert not z[2].any()
        assert torch.autograd.gradcheck(lambda a,b,c: invoke(a,b,c)[0], (x,coarse,theta), eps=2e-5)
        known = torch.zeros_like(mask)
        loss = occ.loss_pair(x,coarse,rho,d,L,theta,mask,known,known)
        assert loss.item() == 0
        for grad in torch.autograd.grad(loss,(x,coarse,theta)):
            assert not grad.any()
        extreme = x.detach()*1e10
        bad = extreme.masked_fill(~mask,torch.nan)
        z,u,v,m,g = invoke(bad,coarse.detach()*1e10,theta.detach())
        assert z.isfinite().all()

    def test_equal_grid_pack(self):
        torch.manual_seed(44)
        model = SRSAACER(JointConfig.fixture())
        x = torch.randn(4099,2,dtype=torch.float64)
        y,known = torch.arange(len(x))%3==1,torch.arange(len(x))%9!=1
        snapshots = []
        calls = []
        hook = model.register_forward_hook(lambda m,a,r: calls.append(r["rho"].size(0)))
        try:
            for packed in (False,True):
                model.zero_grad()
                loss = occ.training_pair(model,x,y,known,2,8,packed=packed)
                loss.backward()
                grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                snapshots.append((loss.detach(),grad))
        finally:
            hook.remove()
        assert calls == [1,1,2]
        torch.testing.assert_close(snapshots[0][0],snapshots[1][0],atol=2e-6,rtol=2e-6)
        difference = snapshots[0][1]-snapshots[1][1]
        assert difference.norm() < 1e-5*snapshots[0][1].norm()

    def test_training_backwards(self):
        torch.manual_seed(31)
        net = SRSAACER(JointConfig.fixture())
        x, obs = random_data(93)
        Y = np.arange(len(x))%2 == 0
        loss = occ.training_pair(net,x,Y,np.ones_like(Y),16,0)
        loss.backward()
        assert loss.isfinite() and loss > 0
        assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
        assert net.scale_meta.weight.grad.abs().sum() > 0
        assert net.occupancy_gate.weight.grad.abs().sum() > 0
        for readout in ("fine","constant","direct_mix","conditional_projection"):
            model = SRSAACER(replace(JointConfig.fixture(),readout=readout))
            assert model.occupancy_gate.weight.requires_grad == (readout not in ("fine","constant"))
            assert model.occupancy_gate.bias.requires_grad == (readout != "fine")


class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = JointConfig.fixture()
        occ.install(self)
        self.jobs = []

    def forward(self,x,obs,t,chan,*,tasks,view):
        assert tasks == "tsad"
        self.jobs.extend([(view["rate"],x.size(1))]*len(x))
        g = rv.make_view(*prepare(x,obs,t,chan,None),**view)
        return {"anomaly_raw": g.x.sum(1), "anomaly_valid":g.seen.any(1), "rho":g.rho, "span":g.span}


class FullDetection(unittest.TestCase):
    def test_window_cache(self):
        x, obs = random_data(4103)
        model = Dummy().eval()
        a, ok = detect(model,x,obs,window_batch=1)
        assert len(model.jobs) == sum(len(set(rv.bounds(len(x),d,k)[0]
                                     for k in range(math.ceil(len(x)/512)))) for d in rv.RATES)
        assert not a[~ok].any()
        np.testing.assert_equal(obs.any(1),ok.numpy())
        values = np.stack([x,x*32+1])
        b, valid = detect_batch(model,values,np.stack([obs]*2),window_batch=4)
        torch.testing.assert_close(b,a.expand_as(b))
        torch.testing.assert_close(valid,ok.expand_as(valid))
        with self.assertRaises(ValueError):
            detect(model,x,obs,time=np.square(np.arange(len(x))))
        y = np.arange(len(x))%2 == 0
        known = np.arange(len(x))%3 == 0
        c, labels = validation_parent(model,[(v,y,known) for v in values])
        truth = detect(model,x)[0][known]
        torch.testing.assert_close(c,truth.repeat(2))
        np.testing.assert_equal(labels.numpy(),np.tile(y[known],2))

    def test_empty_and_short(self):
        model = Dummy().eval()
        for T in (1,7,31,32,33,511,512,513):
            x, obs = random_data(T)
            score, valid = detect(model,x,obs)
            assert len(score) == T
            assert score.isfinite().all()
            assert not score[~valid].any()
            score, valid = detect(model,x,np.zeros_like(obs))
            assert not valid.any() and not score.any()

    def test_csv_support(self):
        from shifted_attention.evaluation.tsb_grid import _inputs
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"table.csv"
            path.write_text("x,y,Label\n1000000000,3,0\n1000000002,,1\n1000000004,5,0\n")
            x, retained = _inputs(path,raw=True)
            assert x.dtype == np.float64 and x.shape == (3,2)
            assert x[1,0]-x[0,0] == 2 and np.isnan(x[1,1])
            np.testing.assert_array_equal(retained,[0,2])
            old, same = _inputs(path)
            assert old.shape == (2,2) and old.dtype == np.float32
            np.testing.assert_array_equal(retained,same)

    def test_checkpoint(self):
        cfg = JointConfig.fixture()
        net = SRSAACER(cfg).eval()
        x, obs = random_data(33)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trusted.pt"
            target = Path(tmp)/"detection.pt"
            torch.save(dict(model_config=asdict(cfg), model=net.state_dict(),
                            contract={"model_config":asdict(cfg),"loss_version":cfg.joint_loss_version}),path)
            original = Predictor(path,"cpu",weights_only=True)
            export_checkpoint(path,target,tasks="tsad")
            release = Predictor(target,"cpu",weights_only=True)
            a,ok = original.detect(x,obs)
            b,valid = release.detect(x,obs)
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            torch.testing.assert_close(ok,valid)
            assert not any(k.startswith("acer_") for k in release.model.state_dict())
