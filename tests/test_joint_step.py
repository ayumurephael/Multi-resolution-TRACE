import torch
from shifted_attention.joint_checks import fixture, bundle, PROFILE
from shifted_attention.config import JointConfig
from shifted_attention.joint_step import Objective, placement, prepare_primary, update
from shifted_attention.model import SRSAACER
from shifted_attention.train import execution_config


def test_placement():
    jobs=placement([(2**(8+i%6), (1,4,8,16,32,64,128)[i%7]) for i in range(24)],
                   [(4,65536,128,96,8),(5,8192,16,10,2),(6,2048,1,2,32)],(64,16),[12]*6)
    flat=[(j.kind,j.slot) for lane in jobs for j in lane]
    for kind in ("clean","masked"):
        assert sorted(i for k,i in flat if k in (kind,"joint"))==list(range(24))
    assert sorted(i for k,i in flat if k=="pair")==[0,1,2]
    assert sum(k=="short" for k,i in flat)==1
    assert len(jobs)==6 and all(jobs)


def test_primary_split_and_full_joint():
    torch.manual_seed(17)
    cfg=execution_config(JointConfig(),PROFILE)
    net=SRSAACER(cfg,activation_extra_gib=2,execution_profile=PROFILE)
    assert sum(p.numel() for p in net.parameters())==33_166_477
    opt=torch.optim.AdamW(net.decay_parameter_groups(.05),betas=(.9,.95),eps=1e-8)
    no_decay={id(p) for p in opt.param_groups[1]["params"]}
    assert id(net.acer_receiver_ab) in no_decay and id(net.acer_competition.weight) not in no_decay
    obj=Objective(net)
    b,c=prepare_primary(fixture(1),"joint",401,17)
    joint,_=obj("joint",b,torch.ones(3),1)
    work=[]; counts=0; split=0
    for k in ("masked","clean"):
        x,f=prepare_primary(fixture(1),k,401,17)
        work.append((k,x)); counts=counts+f
        val,_=obj(k,x,torch.ones(3),1)
        split=split+val
    torch.testing.assert_close(joint,split)
    assert torch.equal(counts,c)
    del joint,split,val
    work.extend([bundle(r)[0][-1] for r in (0,2,4,1)])
    def gradients():
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(),k
        for p in (net.scale_meta.weight, net.occupancy_gate.bias, net.acer_competition.weight):
            assert p.grad.abs().sum()>0
    info=update(obj,opt,1,(work,counts,None),torch.device("cpu"),1,inspect=gradients,amp=False)
    print(info)
    assert abs(info["loss"]-(info["rca"]+info["tsad"]+info["mse"]+.25*(info["pair"]+info["short"])))<1e-5
