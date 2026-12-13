"""Regression checks for the multi-resolution training and inference contracts."""
import copy
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from shifted_attention.config import MultiResolutionConfig
from shifted_attention.model import SRSAACER
from shifted_attention.multiresolution import statistics, equivalent


def sample(n=4,t=269):
    torch.manual_seed(112)
    x = torch.randn(2,t,n,dtype=torch.float64)
    m = torch.rand_like(x) > .18
    m[:,2] = False
    m[:,8:16,0] = True
    channels = torch.ones(2,n,dtype=torch.bool)
    if n > 1:
        channels[1,-1] = False
    clock = 1.e11+torch.arange(t,dtype=x.dtype).pow(1.1).repeat(2,1)
    rows = torch.ones_like(clock,dtype=torch.bool)
    rows[1,17:] = False
    return x,m,clock,channels,rows


def fixture(**kwargs):
    return SRSAACER(replace(MultiResolutionConfig.fixture(),**kwargs)).double()


@pytest.mark.parametrize("width",[8,64,256])
def test_statistics(width):
    x,m,*_ = sample()
    x = x.transpose(1,2).masked_fill(~m.transpose(1,2),torch.nan)
    obs = m.transpose(1,2)
    out = statistics(x,obs,width).numpy()
    for idx in np.ndindex(out.shape[:3]):
        b,c,j = idx
        v = x[b,c,j*width:(j+1)*width].numpy()
        y = v[np.isfinite(v)]
        expected = np.zeros(8)
        if len(y):
            a = [np.diff(v,n=k) for k in (1,2)]
            u,w = (abs(d[np.isfinite(d)]).mean() if np.isfinite(d).any() else 0. for d in a)
            l,q,h = np.quantile(y,[.25,.5,.75])
            expected = [y.mean(),y.std(),y.min(),y.max(),u,w,q,h-l]
        np.testing.assert_allclose(out[idx],expected,atol=1e-12)


def test_unsmoothed_support_and_leakage():
    model = fixture().eval()
    x = torch.tensor([-1.,1.],dtype=torch.float64).repeat(128).reshape(1,256,1)
    obs = torch.ones_like(x,dtype=torch.bool)
    clock = torch.arange(256)[None]
    active = obs[:,0]
    inputs = []
    handle = model.tokenizer.register_forward_pre_hook(lambda m,args: inputs.append(args[0]))
    model(x,obs,clock,active)
    handle.remove()
    for i,seq in enumerate(inputs):
        assert seq.shape[-1] == 32
        torch.testing.assert_close(seq[...,24:],seq.new_tensor([0,1,-1,1,2,4,0,2]).expand_as(seq[...,24:]))
        if i:
            assert torch.count_nonzero(seq[...,:8]) == 0
    chosen = torch.zeros(1,1,32,dtype=torch.bool)
    chosen[:,:,1] = True
    predictions = []
    handle = model.reconstructor.register_forward_hook(lambda m,args,y: predictions.append(y.detach()))
    s0 = model(x,obs,clock,active,reconstruction_mask=chosen)["reconstruction_sse"]
    x[:,8:16] += 9
    s1 = model(x,obs,clock,active,reconstruction_only=True,reconstruction_mask=chosen)["reconstruction_sse"]
    handle.remove()
    assert not torch.isclose(s0,s1)
    torch.testing.assert_close(predictions[0],predictions[1],atol=0,rtol=0)
    s1.backward()
    assert model.unpatch.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.atf.parameters())


@pytest.mark.parametrize("mode",["split","common","none"])
def test_batch_padding_tasks_and_permutation(mode):
    net = fixture(fusion_mode=mode).eval()
    x,m,t,c,r = sample()
    with torch.no_grad():
        out = net(x,m,t,c,r)
        perm = torch.tensor([2,1,3,0])
        other = net(x[:,:,perm],m[:,:,perm],t,c[:,perm],r)
        solo = net(x[1:, :17, :3],m[1:,:17,:3],t[1:,:17],c[1:,:3])
        for task,key,cut in (("tsad","anomaly_logits",17),("rca","root_logits",3)):
            torch.testing.assert_close(out[key],net(x,m,t,c,r,tasks=task)[key])
            torch.testing.assert_close(out[key][1,:cut],solo[key][0])
            torch.testing.assert_close(out[key] if task=="tsad" else out[key][:,perm],other[key])
        blank = net(x,torch.zeros_like(m),t,c,r)
        assert not any(v.any() for v in blank.values())


def test_remat_matches_direct_and_all_gradients():
    net = fixture().train()
    other = copy.deepcopy(net).eval()
    data = sample()
    chosen = torch.zeros(2,4,34,dtype=torch.bool)
    chosen[:,0,1] = True
    def execute(model):
        out = model(*data,reconstruction_mask=chosen)
        loss = out["anomaly_logits"].square().mean()+out["root_logits"].square().mean()+out["reconstruction_sse"]/16
        loss.backward()
        return loss
    torch.testing.assert_close(execute(net),execute(other))
    for (key,w),v in zip(net.named_parameters(),other.parameters()):
        assert w.grad is not None and w.grad.isfinite().all(),key
        torch.testing.assert_close(w.grad,v.grad,atol=1e-9,rtol=1e-7)
    assert (net.tokenizer.skip.weight.grad[:,24:].norm(dim=0)>0).all()
    assert all(w.grad.norm()>0 for w in net.atf.raw.values())


def test_equivalent_and_gradients():
    z = torch.randn(8,3,dtype=torch.float64,requires_grad=True)
    mask = torch.rand_like(z)>.3
    mask[0] = False
    mask[-1] = True
    ok = mask.any(-1)
    assert torch.autograd.gradcheck(lambda x:equivalent(x,mask)[0],z)
    u,live = equivalent(z,mask)
    assert torch.equal(ok,live)
    s = (F.softplus(z)*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    torch.testing.assert_close(u[ok].sigmoid(),-torch.expm1(-s[ok]))
    z = torch.tensor([[-1000.,-1003.,-999.],[1000.,900.,1000.]],requires_grad=True)
    a,_ = equivalent(z,torch.ones_like(z,dtype=torch.bool))
    F.binary_cross_entropy_with_logits(a,torch.tensor([1.,0.])).backward()
    assert z.grad.isfinite().all() and (z.grad.abs().sum(-1)>.49).all()


def test_parameter_ledger():
    model = SRSAACER(MultiResolutionConfig())
    assert sum(p.numel() for p in model.parameters()) == 47044495
    assert sum(p.numel() for p in model.tokenizer.parameters()) == 82688
    assert model.unpatch.weight.data_ptr()!=model.coarse["8"].unpatch.weight.data_ptr()
    assert model.coarse["32"].unpatch.weight.data_ptr()!=model.coarse["8"].unpatch.weight.data_ptr()
