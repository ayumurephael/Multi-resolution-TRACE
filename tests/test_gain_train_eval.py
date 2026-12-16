"""Validate that geometry packing changes only scheduling and right padding."""

import numpy as np
import pytest
import torch

from shifted_attention.config import GainMultiResolutionConfig
from shifted_attention.data import collate
from shifted_attention.model import SRSAACER
from shifted_attention.packed_validation import (
    MAX_EVAL_BATCH, pack_timings, packed_plan, probe_sizes, robust_pack_times)
from shifted_attention.train import execution_config
from shifted_attention.validation import validate


def test_bounds_and_contention():
    assert not probe_sizes(256,1,5)
    assert not probe_sizes(4096,4,40)
    assert probe_sizes(2048,32,32)==(2,)
    assert probe_sizes(512,8,40)==(2,4,8)
    cards=[]
    for rank in range(6):
        recs=[]
        cap = 5 if rank==1 else 32
        for t in (256,512,1024,2048,4096):
            for n in (4,16,32,64):
                def timing(b):
                    # Recurring hardware contention and one cold compile.
                    ms=(10000 if rank==2 and (t,n,b)==(256,16,4)
                        else (4 if rank==0 else 1)*(10 + t*n*b/1000))
                    return dict(seconds=ms/1000.,ok=True)
                recs.append(dict(t=t,n=n,eval=timing(1),
                                 eval_packs={str(b):timing(b) for b in probe_sizes(t,n,cap)}))
        c=dict(evaluation_limits=[(512,16)] if rank==1 else [(4096,64)])
        c["evaluation_packs"]=pack_timings(recs,c)
        cards.append(c)
    robust_pack_times(cards)
    assert cards[2]["evaluation_packs"]["256:16"]["4"] < 100
    assert cards[0]["evaluation_cost_factor"] == 4.
    table=np.zeros(801,dtype=[("t","i4"),("n","i4")])
    rng=np.random.default_rng(19)
    table["t"]=rng.choice([231,249,256,488,501,777,1009,1100,1820,2050],size=len(table))
    table["n"]=rng.choice([4,16,32,64],size=len(table))
    order=rng.permutation(len(table))
    plan=packed_plan(table,order,cards)
    assert plan==packed_plan(table,order,cards)
    assert sorted(i for queue in plan for batch in queue for i in batch)==list(range(len(order)))
    for rank,queue in enumerate(plan):
        for batch in queue:
            t,n=table["t"][batch],table["n"][batch]
            assert n.min()==n.max()
            assert t.max()-t.min()<=max(8,t.min()//4)
            if rank==1:
                assert len(batch)==1 and n.max()<=16 and t.max()<=512
            hi=max(256,1<<(int(t.max())-1).bit_length())
            assert str(len(batch)) in cards[rank]["evaluation_packs"][f"{hi}:{n[0]}"]
    assert min(map(len,plan))>0 and sum(map(len,plan))<len(order)
    assert sum(map(len,plan[0])) < sum(map(len,plan[3]))
    table["t"][0]=8192
    with pytest.raises(ValueError,match="No validated pack"):
        packed_plan(table,order,cards)


class Samples:
    def __init__(self):
        self.table=np.zeros(16,dtype=[("id","S8"),("t","i4"),("n","i4"),("mode","i4"),
                                      ("k","i4"),("family","i4"),("ancestor","i4")])
        self.rows=[]
        g=torch.Generator().manual_seed(19)
        for i in range(16):
            t,n=213+2*i,4
            seen=torch.rand(t,n,generator=g)>.16
            seen[17:28]=False
            if i%3==1:
                seen[:,-1]=False
            self.table[i]=(str(i).encode(),t,n,i%2,i%2,0,i//4)
            self.rows.append(dict(index=i,values=torch.randn(t,n,generator=g)*seen,
                observed=seen,time=torch.rand(t,dtype=torch.float64,generator=g).add_(.3).cumsum(0),
                channel_valid=torch.ones(n,dtype=torch.bool),E=torch.ones(n,dtype=torch.bool),
                R_known=torch.ones(n,dtype=torch.bool),R=torch.arange(n)<i%2,
                Y_known=torch.arange(t)%7!=0,Y=(torch.arange(t)%5==0)&(i%2==1)))
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        return self.rows[i]


@torch.inference_mode()
@pytest.mark.parametrize("device",["cpu","cuda"])
def test_padding_does_not_change_active_predictions(device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(17)
    cfg=(GainMultiResolutionConfig.fixture() if device=="cpu" else
         GainMultiResolutionConfig())
    cfg=execution_config(cfg,"gw-srsa-tiled-v2")
    net=SRSAACER(cfg,execution_profile="gw-srsa-tiled-v2").eval().to(device)
    if device=="cpu":
        net.double()
    samples=Samples().rows[:MAX_EVAL_BATCH]
    def predict(rows):
        b=collate(rows)
        if device=="cpu":
            b["values"]=b["values"].double()
        with torch.autocast(device,enabled=False):
            return net(*(b[k].to(device) for k in ("values","observed","time","channel_valid","row_valid")))
    batch=predict(samples)
    for i,sample in enumerate(samples):
        solo=predict([sample])
        for task in ("root","anomaly"):
            valid=solo[task+"_valid"][0]
            joined=batch[task+"_valid"][i]
            assert torch.equal(joined[:len(valid)],valid) and not joined[len(valid):].any()
            ref=solo[task+"_logits"][0][valid].double()
            observed=batch[task+"_logits"][i][joined].double()
            if device=="cpu":
                torch.testing.assert_close(observed,ref,atol=1e-10,rtol=1e-10)
            else:
                # Packed validation disables mixed precision, as does its
                # geometry pilot. Keep the original strict absolute-error check.
                torch.testing.assert_close(observed,ref,atol=1e-5,rtol=1e-5)


def check(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            check(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            check(x,y)
    elif isinstance(a, float):
        assert b == pytest.approx(a, abs=1e-13, rel=1e-13)
    else:
        assert a == b


@pytest.mark.parametrize("purpose",["selection","calibration","test"])
def test_reports_unchanged(tmp_path,purpose):
    class Deterministic(torch.nn.Module):
        def forward(self,x,obs,t,channels,rows):
            return dict(anomaly_logits=x[:,:,0],root_logits=x[:,0,:],
                        anomaly_valid=obs.any(-1),root_valid=obs.any(1))
    d=Samples()
    model=Deterministic()
    order=np.arange(len(d))[::-1].copy()
    cards=[dict(evaluation_limits=[(256,4)],evaluation_packs={"256:4":{"1":5.,"2":6.,"4":7.,"8":9.}})]
    out=[]
    for b in (1,8):
        path=tmp_path/f"sample-{b}.json"
        out.append(validate(model,d,order,path,torch.device("cpu"),b,0,purpose=purpose,
                            evaluation_cards=cards if b>1 else None))
    assert out[0]["denominators"]==out[1]["denominators"]
    assert out[0]["denominators"]["windows"]==len(order)
    for key in ("threshold","selection_score","root_map","point_ap","root_pooled","point_pooled"):
        check(out[0][key],out[1][key])
    if purpose=="test":
        def read(report):
            stats=np.load(tmp_path/report["ancestor_points"])
            from collections import Counter
            totals=Counter()
            for row in stats:
                for k in ("known","positive"):
                    totals[int(row["ancestor"]),float(row["probability"]),k]+=int(row[k])
            return totals
        assert read(out[0])==read(out[1])
