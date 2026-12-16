"""Contention-aware execution still realizes the exact two-view objective."""
import hashlib
import numpy as np

from launch_trace.geometry import LENGTHS, WIDTHS, safe_bounds
from shifted_attention.activation_policy import activation_policy
from shifted_attention.config import GainMultiResolutionConfig, MultiResolutionConfig
from shifted_attention.gw_placement import calibrate,place
from shifted_attention.view_receipt import audit_update
from shifted_attention.view_schedule import make_plan


def fixtures():
    records=[]
    for r in range(6):
        rows=[]
        for t in LENGTHS:
            for n in WIDTHS:
                dt=.32 + (1 if r in (3,4) else 3)*t*n/131072
                if t==256 and n==16:dt+=9
                rows.append(dict(n=n,t=t,joint=dict(ok=r!=1 or n*t<=8192,seconds=dt)))
        limits={key:safe_bounds(rows,"joint") for key in ("joint","clean","masked")}
        records.append(dict(rows=rows,card=dict(limits=limits)))
    calibrate(records)
    return [r["card"] for r in records]


def test_compile_outlier_and_views():
    cards=fixtures()
    assert cards[3]["train_cost"]["256:16"] < 1000
    cfg=GainMultiResolutionConfig()
    m=hashlib.sha256(b"fixed").hexdigest()
    rng=np.random.default_rng(17)
    for trial in range(120):
        rows=np.zeros(24,dtype=[("t","i4"),("n","i4")])
        rows["n"]=rng.choice(WIDTHS,size=24)
        rows["t"]=rng.choice(LENGTHS,size=24)
        rows[0]=(8192,128)
        rows[1]=(129,4)
        ids=rng.permutation(24)
        phase,groups=make_plan(rows,ids,cfg,cards)
        assert phase=="weighted" and all(groups)
        assert all(rows[ids[i]]["t"]*rows[ids[i]]["n"]<=8192 for i,_ in groups[1])
        seen=[[(i,ids[i],k,m) for i,k in group] for group in groups]
        _,pairs=audit_update(0,ids,groups,seen,weighted=True)
        assert len(pairs)==24 and np.all(pairs<192)
        if sum((rows["t"]==8192) & (rows["n"]==128))==1:
            assert set(pairs[ids==0].ravel()//32)<={3,4}
    assert place([(8192,128)]*24,cards) is None


def test_direct_is_separately_admitted():
    assert not activation_policy(GainMultiResolutionConfig(),1,16,1024,20).block
    assert activation_policy(GainMultiResolutionConfig(),1,128,1024,44).block
    assert activation_policy(MultiResolutionConfig(),1,16,1024,20).block
