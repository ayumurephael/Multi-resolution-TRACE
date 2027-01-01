"""TRACE donor redundancy: formula, missing data, memory and first derivatives."""
import pytest
import torch
from torch.autograd.graph import saved_tensors_hooks

from shifted_attention.gw_gram import patch_gram
from shifted_attention.gw_srsa import _unit, affinities
from shifted_attention.gw_reference import affinities as reference


@pytest.mark.parametrize("values,target", [
    ([1.,1.,1.,1.], 1.), ([0.,0.,1.,0.], .25),
    ([1.,1.,-1.,-1.], 1.), ([.5,.5,.5,.5], .25),
])
def test_squaring_precedes_time_average(values, target):
    c = torch.tensor(values, dtype=torch.double)
    k = c.new_zeros(1,1,1,4,2,2)
    k[...,0,0] = 1
    k[...,1,0] = c
    k[...,1,1] = (1-c.square()).sqrt()
    g = patch_gram(k, torch.ones_like(k[...,0],dtype=torch.bool), 3)
    torch.testing.assert_close(g[0,0,0,0,1], c.new_tensor(target))
    torch.testing.assert_close(g[0,0,0,0,1], c.mean().square()+c.var(unbiased=False))


def test_missing_geometry_uses_donor_counts_not_pairwise_overlap():
    # Donors 0/1/2/3 have one/three/two/zero nondegenerate observations.
    k = torch.ones(1,1,1,3,4,1, dtype=torch.double, requires_grad=True)
    vis = torch.tensor([[1,1,1,0],[0,1,1,0],[0,1,1,0]],dtype=torch.bool)
    k0 = k.clone()
    k0[...,0,2,:]=0
    v,ok = _unit(k0,vis,1.e-6)
    g = patch_gram(v,ok,2)[0,0,0]
    a,b = 1/(3**.5),2/(6**.5)
    expected=k.new_tensor([[1,a,0,0],[a,1,b,0],[0,b,1,0],[0,0,0,0]])
    torch.testing.assert_close(g,expected)
    assert torch.linalg.eigvalsh(g).min()>=-1.e-12
    assert torch.autograd.grad(g.sum(),k)[0][~ok].eq(0).all()


def test_lifted_features_and_gradcheck():
    torch.manual_seed(123)
    key = torch.randn(1,1,2,5,3,3,dtype=torch.double,requires_grad=True)
    vis = torch.rand(key.shape[:-1]) > .25
    def fn(x):
        k,ok=_unit(x,vis,1.e-6)
        return patch_gram(k,ok,2)
    k,ok=_unit(key,vis,1.e-6)
    phi=(k[...,None]*k[...,None,:]).transpose(3,4).flatten(4)
    phi=phi/ok.sum(3).clamp_min(1.).double().sqrt().unsqueeze(-1)
    g=fn(key)
    torch.testing.assert_close(g,phi @ phi.mT)
    assert torch.autograd.gradcheck(fn,(key,),fast_mode=True)


def test_no_quadratic_saved_tensor():
    x=torch.randn(1,2,2,31,13,7,requires_grad=True)
    k,ok=_unit(x,torch.ones_like(x[...,0],dtype=torch.bool),1.e-6)
    shapes=[]
    with saved_tensors_hooks(lambda a: shapes.append(a.shape) or a,lambda a:a):
        g=patch_gram(k,ok,8)
    assert all(s in (k.shape,g.shape) for s in shapes)
    g.sum().backward()
    assert x.grad.isfinite().all()


@pytest.mark.parametrize("device",["cpu","cuda"])
@pytest.mark.parametrize("p,tile",[(1,8),(35,16),(131,128)])
def test_masked_affinity_and_gram_vjp(device,p,tile):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(560)
    dt=torch.float32 if device=="cuda" else torch.float64
    opt=dict(device=device,dtype=dt,requires_grad=True)
    q,k=[torch.randn(2,2,2,17,p,8,**opt) for _ in range(2)]
    a=torch.linspace(.5,5,4,**opt).reshape(2,2)
    observed=torch.rand((2,17,p),device=device)>.35
    observed[:,0]=False
    observed[1]=False
    with torch.no_grad():
        k[0,0,0,1,::2]=0
        k[0,1,0,2]=1.e-9
    now=affinities(q.transpose(3,4).contiguous(),k.transpose(3,4).contiguous(),observed,a,1.e-6,(17,17,tile))
    ref=reference(q,k,observed,a)
    weights=(torch.randn_like(now[0]), torch.randn_like(now[1]))
    tol=dict(atol=4.e-5,rtol=5.e-4) if device=="cuda" else dict(atol=1.e-10,rtol=1.e-9)
    actual=torch.autograd.grad(now[:2],(q,k,a),weights)
    expected=torch.autograd.grad(ref[:2],(q,k,a),weights)
    torch.testing.assert_close(now[2],ref[2],rtol=0,atol=0,check_dtype=False)
    for x,y in zip(now[:2]+actual,ref[:2]+expected):
        torch.testing.assert_close(x,y,**tol)
    assert (now[1]>=0).all()
    torch.testing.assert_close(now[1],now[1].mT,rtol=0,atol=0)
    assert torch.linalg.eigvalsh(now[1].double()).min()>=-tol["atol"]
    assert actual[1][1].eq(0).all()
    assert actual[1][0,0,0,1,::2].eq(0).all()


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA")
@pytest.mark.parametrize('n,p',[(64,257),(128,1024)])
def test_long_gram_accelerator(n,p):
    from shifted_attention.gw_gram import _PatchSquareSum
    torch.manual_seed(627)
    valid=torch.rand((1,2,2,p,n),device="cuda")>.12
    k=torch.randn(1,2,2,p,n,32,device='cuda')
    k=torch.nn.functional.normalize(k,dim=-1).masked_fill(~valid[...,None],0.).requires_grad_()
    w=valid.sum(3,dtype=k.dtype).clamp_min(1.).rsqrt()
    expected=_PatchSquareSum.apply(k,64)*(w.unsqueeze(-1)*w.unsqueeze(-2))
    actual=patch_gram(k,valid,128)
    v=torch.randn_like(actual).transpose(-1,-2)
    torch.testing.assert_close(expected,actual,rtol=4.e-5,atol=1.e-6)
    torch.testing.assert_close(torch.autograd.grad(expected,k,v)[0],
                               torch.autograd.grad(actual,k,v)[0],rtol=1.e-4,atol=1.e-6)
