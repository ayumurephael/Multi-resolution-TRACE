"""Independent, edge-enumerating oracle for the mass-weighted joint read."""
import pytest
import torch

from shifted_attention.gw_lag import read_mixture


def _oracle(q, kv, pi, null, vis, bias):
    # Independent construction in probability space, with explicit donor edges.
    dtype = q.dtype
    b, h, i, p, d = q.shape
    k, r = pi.size(2), bias.size(1)//2
    edges = pi[..., None] * vis[:, None, None, None].to(dtype)
    mass = edges.sum(-2)
    raw = torch.einsum('bhkijn,bhjnd->bhiknd', edges, torch.where(vis[:,None,:,:,None], kv, 0.))
    live = mass > 0
    den = mass + null[..., None] + 1.e-6
    scale = torch.where(live, 1./den, 0.).transpose(2, 3)
    conf = (mass.transpose(2, 3) * scale).flatten(-2)
    key, val = (raw * scale[..., None]).flatten(3,4).chunk(2,-1)
    t = torch.arange(p, device=q.device)
    offset = (t[:, None] - t.repeat(k)[None]).clamp(-r, r) + r
    z = (q @ key.transpose(-2, -1)) / d**.5 + bias[:, offset][None,:,None]
    z = z.masked_fill(~live.transpose(2,3).flatten(-2).unsqueeze(-2), -torch.inf)
    z = z.masked_fill(~live.any(dim=(2,4))[:,:,:,None,None], 0.)
    e = (z-z.detach().amax(-1,keepdim=True)).exp() * conf[..., None, :]
    total = e.sum(-1,keepdim=True)
    return (e / torch.where(total > 0, total, 1.)) @ val


def _compare(b, h, i, n, p, d, time_tile, source_tile, remat, device, dt, atol):
    torch.manual_seed(17)
    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dt)
    q = rand(b, i, p, h, d).permute(0, 3, 1, 2, 4).requires_grad_()
    visible = rand(b, n, p) > -.4
    visible[0, :, 0] = True
    if p > 1:
        visible[0, :, -1] = False
    if b > 1:
        visible[1] = False
    kv = rand(b, h, n, p, d*2).masked_fill(~visible[:,None,:,:,None],torch.nan).requires_grad_()
    pi = rand(b, h, 2, i, n).clamp_min(0)
    pi[0,0,0] = 0.
    pi[0,1] = 0.
    pi[0,0,1,0,0] = 1.
    pi = (pi / pi.sum(-1,keepdim=True).clamp_min(2.)).requires_grad_()
    null = (1.-pi.detach().sum(-1)).clamp_min(0).requires_grad_()
    bias = rand(h, 17).requires_grad_()
    inputs = q, kv, pi, null, visible, bias
    actual = read_mixture(*inputs, time_tile=time_tile, source_tile=source_tile,
                          use_lag_vjp=True, remat=remat)
    expect = _oracle(*inputs)
    assert actual[0,1].count_nonzero() == 0
    assert actual[0,0].count_nonzero() > 0
    torch.testing.assert_close(actual, expect, atol=atol, rtol=atol*10)
    grad = rand(*expect.shape)
    variables = q, kv, pi, null, bias
    observed = torch.autograd.grad(actual, variables, grad)
    target = torch.autograd.grad(expect, variables, grad)
    for a, e in zip(observed, target):
        torch.testing.assert_close(a, e, atol=atol*5, rtol=atol*50)
    assert observed[0][0,1].count_nonzero()==0
    assert observed[2][0,0,0].count_nonzero()==0


@pytest.mark.parametrize("p,t,s,remat", [(1,1,1,False),(1,8,9,True),(13,3,4,True),
                                         (13,4,13,False),(14,5,29,True),(25,31,128,False)])
def test_tiled_against_donor_oracle(p,t,s,remat):
    _compare(2,3,4,7,p,4,t,s,remat,"cpu",torch.float64,1.e-11)


@pytest.mark.parametrize("tiny",[0.,1.e-9,1.e-3,1.])
def test_confidence_limit_and_live_branch_derivative(tiny):
    dt=torch.float64
    q=torch.zeros(1,1,1,1,1,dtype=dt)
    kv=torch.tensor([0.,1.],dtype=dt).view(1,1,1,1,2)
    pi=torch.tensor([1.,tiny],dtype=dt).view(1,1,2,1,1).requires_grad_()
    null=1.-pi.sum(-1)
    vis=torch.ones((1,1,1),dtype=torch.bool)
    bias=torch.zeros(1,17,dtype=dt)
    y=read_mixture(q,kv,pi,null,vis,bias,time_tile=1,source_tile=1,use_lag_vjp=False,remat=False)
    dp=torch.autograd.grad(y,pi)[0].flatten()[1]
    expect=(1.+tiny**2)/((1.+tiny)*(1.+1.e-6))
    derivative=((tiny**2+2*tiny-1.)/((1.+tiny)**2*(1.+1.e-6))) if tiny else 0.
    assert abs(y.item()-expect)<1.e-12
    assert abs(dp.item()-derivative)<1.e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA precision check")
@pytest.mark.parametrize("p", [8,37,128,257])
def test_cuda_lag_vjp(p):
    _compare(2,8,3,7,p,32,64,128,True,"cuda",torch.float32,2.e-5)
