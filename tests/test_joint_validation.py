"""Coverage and exact tie handling for joint development selection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from shifted_attention.config import JointConfig
from shifted_attention import joint_validation as jv
from shifted_attention import occupancy, raw_views
from shifted_attention.multiresolution import prepare
from shifted_attention.validation import average_precision


class SampleSet:
    split = "validation"
    table = np.array([(13,4,0),(10,4,1),(12,4,1),(9,4,3),(7,1,2),(8,4,2)],
                     dtype=[("t","i8"),("n","i8"),("mode","i8")])
    order = np.asarray([3,1,0,4,2,5])
    parents = np.array([(8,4),(8,4),(19,1),(33,4)],dtype=[("T","i8"),("N","i8")])

    def __getitem__(self,idx):
        t,n,_ = self.table[idx]
        t,n = int(t),int(n)
        # Window 2 is all positive; 1,3 and 5 are rankable.
        y = torch.full((n,),idx==2,dtype=torch.bool)
        y[0 if idx==1 else -1] = True
        x = torch.ones((t,n),dtype=torch.float64)
        obs = torch.ones_like(x,dtype=torch.bool)
        obs[:,-1] = False
        return dict(values=x,observed=obs,time=torch.arange(t).double(),channel_valid=torch.ones_like(y),
                    R=y,R_known=torch.ones_like(y),E=torch.ones_like(y))

    def parent(self,idx):
        t,n = map(int,self.parents[idx])
        time = torch.arange(t)
        x = torch.stack([time%5]*n,-1).double()
        return dict(values=x,observed=torch.ones_like(x,dtype=torch.bool),time=time.double(),
                    channel_valid=torch.ones(n,dtype=torch.bool),Y=(time+idx)%3==0,Y_known=time%4!=0)


class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = JointConfig.fixture()
        occupancy.install(self)

    def forward(self,x,o,t,c,rows=None,tasks="rca",view=None):
        assert not self.training
        if tasks=="rca":
            # First three sensors tie, the fourth has no evidence.
            v = o.any(1)
            return dict(root_valid=v,root_prob=v.float()*.75)
        grid = raw_views.make_view(*prepare(x,o,t,c,rows),**view)
        return dict(anomaly_raw=grid.x.mean(1),anomaly_valid=grid.seen.any(1),rho=grid.rho,span=grid.span)


class Selection(unittest.TestCase):
    def test_ties(self):
        torch.manual_seed(81)
        score = torch.randint(0,4,(31,127))
        known = torch.rand(31,127) < .8
        label = torch.rand(31,127) < .2
        a = jv._macro_ap(score,known,label).numpy()
        b = [average_precision(s[k].numpy(),y[k].numpy()) for s,k,y in zip(score,known,label)]
        np.testing.assert_allclose(a,b,atol=1e-14)

    def test_rank_coverage(self):
        ds, model = SampleSet(), Dummy()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = jv.validate(model,ds,"cpu",folder)
            assert model.training
            assert report == json.loads((folder/"selection.json").read_text(encoding="utf-8"))
            assert report["root_rankable"] == report["root_unseen"] == 3
            assert report["parent_records"] == 4
            assert report["parent_known"] == sum(int(ds.parent(i)["Y_known"].sum()) for i in range(4))
            assert abs(report["root_map"] - (1/3+1/4+1/4)/3) < 1e-12
            assert report["score"] == .5*(report["root_map"]+report["point_ap"])
            model.eval()
            for group,run,order,widths,sizes in (
                    ("point",jv._point_part,np.arange(4),ds.parents["N"],ds.parents["T"]),
                    ("root",jv._root_part,ds.order,ds.table["n"],ds.table["t"])):
                paths = [folder/f"{group}{r}.npz" for r in range(6)]
                for r in range(6):
                    ids = jv._part(order,widths,sizes,r,6)
                    run(model,ds,ids,torch.device("cpu"),paths[r])
                parts = jv._merge(group,paths,order)
                for key,value in parts.items():
                    assert abs(value-report[key]) < 1e-14
            with self.assertRaises(ValueError):
                jv.validate(model,ds,"cpu",folder,indices=[0,0])
            ds.split="test"
            with self.assertRaises(ValueError):
                jv.validate(model,ds,"cpu",folder)
