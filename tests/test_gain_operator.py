"""Operator contract and H100 parity. No real/holdout inputs used here."""
import math
from dataclasses import replace

import pytest
import torch

from shifted_attention import gw_reference as ref
from shifted_attention.config import GainMultiResolutionConfig
from shifted_attention.gw_srsa import GainSRSA
from shifted_attention.gw_mm import solve_mm, certify_row


@pytest.mark.parametrize("device",["cpu","cuda"])
@pytest.mark.parametrize("n,p",[(1,3),(4,1),(7,37),(8,8)])
def test_paired(device,n,p):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("GPU only")
    torch.manual_seed(218)
    torch.set_num_threads(2)
    dtype=torch.float64 if device=="cpu" else torch.float32
    cfg=replace(GainMultiResolutionConfig(),checkpoint_blocks=False,channel_chunk_size=3,
                source_chunk_size=32,time_chunk_size=32,lme_receivers=3,lme_positions=11,lme_sources=4)
    model=GainSRSA(cfg,use_lag_vjp=device=="cuda").to(device=device,dtype=dtype)
    oracle=ref.GainSRSA().to(device=device,dtype=dtype)
    with torch.no_grad():
        model.eta.flatten()[:3].fill_(10.)
        model.eta.flatten()[5:9].fill_(-2.)
        model.xi.flatten()[2:5].fill_(1.8)
        model.lag_bias.normal_(std=.2)
    oracle.load_state_dict(model.state_dict())
    z,r=[torch.randn(2,n,p,256,device=device,dtype=dtype,requires_grad=True) for _ in range(2)]
    query=torch.rand(2,n,p,device=device)>.08
    vis=query & (torch.rand_like(query.float())>.1)
    vis[1,:]=False
    vis[0,0,0]=query[0,0,0]=True
    out=model(z,r,query,vis)
    expected=oracle(z,r,query,vis)
    assert out[1].eq(0).all() and out[~query].eq(0).all()
    tol=(2e-10,2e-9) if dtype==torch.float64 else (2e-5,2e-4)
    torch.testing.assert_close(out,expected,atol=tol[0],rtol=tol[1])
    v=torch.randn_like(out)/math.sqrt(n*p)
    def vjp(y,net):
        params=[dict(net.named_parameters())[key] for key in sorted(dict(net.named_parameters()))]
        return torch.autograd.grad(y,[z,r]+params,v)
    dx,dy=vjp(out,model),vjp(expected,oracle)
    for x,y in zip(dx,dy):
        torch.testing.assert_close(x,y,atol=5*tol[0],rtol=5*tol[1])
    diag=model.route_weights(z,vis)
    assert diag["pair_valid"].shape==(2,8,2,n,n)
    assert diag["weights"].diagonal(dim1=-2,dim2=-1).eq(0).all()
    assert diag["weights"][~diag["pair_valid"]].eq(0).all()
    torch.testing.assert_close(diag["weights"].sum(-1)+diag["null"], torch.ones_like(diag["null"]))
    assert diag["null"][1].eq(1.).all()
    if device=="cuda":
        print("GW forward, VJP max abs",n,p,float((out-expected).abs().max().detach()),
              max(float((x-y).abs().max()) for x,y in zip(dx,dy)))


@pytest.mark.parametrize("n",[2,4,7,8,16,32,64,119,128])
@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA")
def test_mm_accelerator(n):
    torch.manual_seed(17)
    features=torch.nn.functional.normalize(torch.randn(1,8,2,n,32,device="cuda"),dim=-1)
    gram=(features @ features.mT).square().requires_grad_()
    gain=(torch.rand_like(gram)-.3).relu()
    gain[...,0,:]=0.
    gain[:,0,1,1,:]=.6
    gamma=.05+torch.rand(1,8,2,1,1,device="cuda")
    gain.requires_grad_()
    gamma.requires_grad_()
    values=solve_mm(gain,gram,gamma,accelerated=True)
    control=solve_mm(gain,gram,gamma,accelerated=False)
    v=[torch.randn_like(t) for t in values]
    def grad(out):
        return torch.autograd.grad(out,(gain,gram,gamma),v)
    for a,b in zip(values+grad(values),control+grad(control)):
        torch.testing.assert_close(a,b,atol=1.e-4,rtol=1.e-3)


def test_can_reenter_and_verify_lower_bound():
    u=torch.tensor([.8,.5,.216],dtype=torch.float64)
    g=torch.tensor([[1.,.5,0],[.5,1.,0],[0.,0.,1.]],dtype=u.dtype)
    p,nu,states=solve_mm(u,g,torch.tensor(.6,dtype=u.dtype),history=True)
    assert states[0][-1]==0 and states[1][-1]>0 and nu==0
    l,h,fix=certify_row(u,g,.6,p,states[0])
    assert l<=h and fix<1.e-12


def test_degenerate_endpoint_and_tie():
    cfg=GainMultiResolutionConfig.fixture()
    layer=GainSRSA(cfg).double()
    z=torch.randn(1,5,9,16,dtype=torch.float64)
    z[:,1]=0.
    z[:,2]=z[:,3]
    diag=layer.route_weights(z,torch.ones_like(z[...,0],dtype=torch.bool))
    assert not diag["pair_valid"][...,1].any()
    assert not diag["pair_valid"][...,1,:].any()
    torch.testing.assert_close(diag["weights"][...,0,2],diag["weights"][...,0,3])
    torch.testing.assert_close(diag["gram"][...,2,3],torch.ones_like(diag["gram"][...,2,3]))
