"""Full-width eight-layer dual-view parity with the independent dense formulation."""
import torch
from shifted_attention import GainMultiResolutionConfig, SRSAACER
from shifted_attention.gw_reference import GainSRSA as Oracle
from shifted_attention.mechanism import probe_batch


def test_reference_graph():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    cfg=GainMultiResolutionConfig(acer_backend="dense",checkpoint_decoder=False,checkpoint_blocks=False)
    ref=SRSAACER(cfg)
    for block in ref.blocks:
        block.channel_attention=Oracle()
    net=SRSAACER(GainMultiResolutionConfig(acer_backend="dense"),execution_profile="gw-srsa-tiled-v2")
    net.load_state_dict(ref.state_dict(),strict=True)
    assert sum(w.numel() for w in net.parameters())==33_161_345
    t=257
    x=torch.randn(2,t,4)
    time=1e10+torch.arange(t,dtype=torch.float64).expand(2,t)**1.05
    channels=torch.tensor([[1,1,1,1],[1,1,1,0]]).bool()
    rows=torch.arange(t)[None,:]<torch.tensor([[257],[203]])
    seen=(torch.rand_like(x)>.13)&channels[:,None]&rows[:,:,None]
    seen[:,16:24,0]=True
    seen[0,64:72]=False
    chosen=torch.zeros(2,4,33,dtype=torch.bool)
    chosen[:,0,2]=True
    def step(m):
        o=m(x,seen,time,channels,rows,reconstruction_mask=chosen)
        loss=torch.nn.functional.softplus(o["root_logits"][o["root_valid"]]).mean()
        loss=loss+torch.nn.functional.softplus(o["anomaly_logits"][o["anomaly_valid"]]).mean()
        loss=loss+o["reconstruction_sse"]/16
        loss.backward()
        return {k:v.detach() for k,v in o.items()}
    left,right=step(net),step(ref)
    for key,val in left.items():
        torch.testing.assert_close(val,right[key],atol=2.e-5,rtol=2.e-4)
    errors=[]
    for key,w in net.named_parameters():
        oracle=ref.get_parameter(key)
        assert w.grad is not None and oracle.grad is not None, key
        errors.append((float((w.grad-oracle.grad).abs().max()),key))
        torch.testing.assert_close(w.grad,oracle.grad,atol=1.e-4,rtol=1.e-3,msg=key)
    print("graph parity, parameter tensors:",len(errors),"max gradient error:",max(errors),
          "logits:",{k:float((v-right[k]).abs().max()) for k,v in left.items() if 'logit' in k})
    batch=dict(values=x,observed=seen,time=time,channel_valid=channels,row_valid=rows)
    probe=probe_batch(net.eval(),batch,layers=[7])
    assert set(probe["layers"])=={"clean/1/7","clean/8/7","clean/32/7"}
