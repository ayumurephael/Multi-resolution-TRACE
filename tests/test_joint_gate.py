import json
import math
import pytest
from shifted_attention.joint_runtime import certify, hours, train_contract
from shifted_attention.joint_step import placement

def test_time_memory_and_data_gates():
    dev=dict(root_map=.7,point_ap=.6,score=.65,root_windows=168000,parent_records=1400,
             root_seconds=2000.,point_seconds=1800.)
    cards=[dict(rank=r,reserved_gib=22,allocated_gib=20,free_gib=8) for r in range(6)]
    assert certify([4.]*96,cards,dev,5)["passed"]
    assert not certify([4.2]*96,cards,dev,5)["passed"]
    assert abs(hours(4.,0,2)-47.116666666667)<1e-8
    cards[-1]["free_gib"]=7.999
    assert not certify([.5]*96,cards,dev,5)["passed"]
    with pytest.raises(ValueError):
        certify([.5]*96,cards,dict(dev,root_windows=1000),5)
    with pytest.raises(ValueError):
        certify([.5]*95,cards,dev,5)
    with pytest.raises(ValueError):
        certify([.5]*96,cards,dev,float("nan"))


def test_stress_never_concurrent_long_branches():
    lanes=placement([(8192,128)]*24,[(n,65536,128,127,32) for n in range(3)],(512,128),[44]*6)
    for k,num in (("joint",0),("masked",24),("clean",24),("short",1),("pair",3)):
        assert sum(j.kind==k for lane in lanes for j in lane)==num
    class Manifest:
        hashes={"v": "sha"}
    c=train_contract("ref",Manifest(),Manifest(),[44]*6)
    assert c==json.loads(json.dumps(c))
