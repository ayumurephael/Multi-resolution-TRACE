"""A deterministic, full-width one-vs-six update equivalence test, separate from training data."""
from pathlib import Path
import tempfile
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import JointConfig
from .joint_step import prepare_primary, batch_of, Objective, update
from .joint_pack import pack_small, pack_fast
from .model import SRSAACER
from .train import execution_config

PROFILE="gw-srsa-tiled-v2"


def fixture(index):
    g=torch.Generator().manual_seed(457+index)
    t=41+index%8
    n=4
    x=torch.randn(t,n,generator=g,dtype=torch.float64)
    x[:,-1]=0
    x[t//2:,-1]=2
    observed=torch.rand(t,n,generator=g)>.16
    return dict(values=x,time=torch.arange(t,dtype=torch.float64),
                observed=observed,channel_valid=torch.ones(n,dtype=torch.bool),
                R=torch.arange(n)==index%n,R_known=torch.arange(n)!=index%(n+1),
                E=torch.ones(n,dtype=torch.bool),Y=torch.arange(t)>t//3,
                Y_known=torch.arange(t)%5!=1)


def bundle(rank):
    work=[]
    counts=torch.zeros(3,dtype=torch.int64)
    for i in range(4*rank,4*rank+4):
        b,c=prepare_primary(fixture(i),"joint",i+400,17)
        counts+=c
        work.append(("joint",b))
    if rank in (0,2,4):
        x=fixture(10+rank)
        work.append(("pair",dict(values=x["values"],Y=x["Y"],Y_known=x["Y_known"],d=2**(rank+1),k=0)))
    if rank==1:
        b=batch_of(fixture(54))
        b["reference"]=b["values"][:,:5].clone()
        b["reference_observed"]=b["observed"][:,:5].clone()
        b["rca"]=b["R_known"] & b["E"]
        work.append(("short",b))
    return work,counts,None


def parity(device):
    rank=dist.get_rank()
    torch.manual_seed(17)
    cfg=execution_config(JointConfig(),PROFILE)
    net=SRSAACER(cfg,activation_extra_gib=2,execution_profile=PROFILE).to(device)
    total=sum(p.numel() for p in net.parameters())
    if total!=33_166_477:
        raise ValueError(f"Parameter ledger mismatch {total}")
    mx=DDP(Objective(net),device_ids=[device.index],broadcast_buffers=False,gradient_as_bucket_view=True)
    params={k:p for k,p in net.named_parameters() if p.requires_grad}
    def optimizer(m):
        return torch.optim.AdamW(m.decay_parameter_groups(.05),lr=3e-4,betas=(.9,.95),eps=1e-8,fused=True)
    ref={}
    if rank==0:
        torch.manual_seed(17)
        control=SRSAACER(cfg,activation_extra_gib=2,execution_profile=PROFILE).to(device)
        control.load_state_dict(net.state_dict())
        packs=[bundle(i) for i in range(6)]
        joined=(sum([x[0] for x in packs],[]),sum(x[1] for x in packs),None)
        def remember():
            for k,p in control.named_parameters():
                if p.requires_grad:
                    ref[k]=p.grad.detach().clone()
        expected=update(Objective(control),optimizer(control),1,joined,device,1,inspect=remember,amp=False)
    dist.barrier()
    report={"parameter_count":total}
    def check():
        if rank:
            return
        delta=torch.stack([(p.grad-ref[k]).abs().max() for k,p in params.items()])
        norm=torch.stack([ref[k].square().sum() for k in params]).sum()
        diff=torch.stack([(p.grad-ref[k]).square().sum() for k,p in params.items()]).sum()
        rel=(diff/norm.clamp_min(1e-30)).sqrt().item()
        report.update(gradient_max=delta.max().item(),gradient_relative_l2=rel)
        if not rel < 5e-5:
            raise AssertionError(report)
    local,counts,_ = bundle(rank)
    fast = os.getenv("MRTRACE_FAST48")=="1"
    packed = (pack_fast if fast else pack_small)(local,2)
    assert len(packed) == len(local)-(3 if fast else 2)
    actual=update(mx,optimizer(net),1,(packed,counts,None),device,6,inspect=check,amp=False)
    if rank==0:
        assert actual["counts"]==expected["counts"]
        for key in ("loss","numerators","grad_norm"):
            torch.testing.assert_close(torch.tensor(actual[key]),torch.tensor(expected[key]),atol=1e-5,rtol=2e-5)
        report.update(actual=actual,expected=expected)
        drift=torch.stack([(p-params[k]).abs().max().detach() for k,p in control.named_parameters()
                           if p.requires_grad]).max().item()
        if not drift<=2.1e-7:
            raise AssertionError(f"Parameter update discrepancy {drift}")
        report["max_weight_drift"]=drift
    dist.barrier()
    return report
