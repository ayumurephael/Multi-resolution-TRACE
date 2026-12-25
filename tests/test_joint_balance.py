"""Bounded dispatch invariants, independent of step number or sample labels."""
from itertools import permutations
from math import isfinite
import random

import pytest
import torch

from shifted_attention.joint_balance import balanced, _units, _pair, _time
from shifted_attention.joint_pack import pack_fast
from shifted_attention.joint_step import placement


PARENTS = [(i,65536,128,127,d) for i,d in enumerate((2,8,32))]
CROP = (512,128)
MAXIMUM = [(8192,128)]*24


def checked(shapes,pairs,budgets):
    plan = balanced(shapes,pairs,CROP,budgets)
    assert plan == balanced(shapes,pairs,CROP,budgets)
    assert len(plan)==6 and all(plan)
    flat = [j for lane in plan for j in lane]
    assert all(isfinite(j.cost) and j.cost>0 for j in flat)
    for kind in ("clean","masked"):
        assert sorted(j.slot for j in flat if j.kind in ("joint",kind))==list(range(24))
    assert sorted(j.slot for j in flat if j.kind=="pair")==[0,1,2]
    assert [j.slot for j in flat if j.kind=="short"]==[0]
    for lane,b in zip(plan,budgets):
        cap = 1048576 if b>=6 else 131072 if b>=2 else 32768
        for j in lane:
            if j.kind=="pair":
                _,t,n,_,_ = pairs[j.slot]
                assert b>=2 or min(t,2048)*n<=32768
            elif j.kind!="short":
                t,n = shapes[j.slot]
                assert t*n<=cap and (j.kind=="joint")== (t*n<131072)
    return plan


def test_all_stress_rank_permutations():
    for budgets in sorted(set(permutations((20,12,2,20,1,2)))):
        lanes = checked(MAXIMUM,PARENTS,budgets)
        assert [j.kind for j in lanes[budgets.index(1)]]==["short"]
        for lane,b in zip(lanes,budgets):
            if b==2:
                assert all(j.kind=="pair" for j in lane)
            if b>=6:
                assert any(j.kind=="clean" for j in lane)


def test_geometry_mixed_and_uniform():
    rng = random.Random(17)
    for i in range(120):
        budgets = rng.choice([[2,6,12,1,2,20],[2,6,6,6,2,0],[44]*6,[2,2,2,6,6,6]])
        rng.shuffle(budgets)
        shapes = [(rng.randint(180,8192),rng.choice((1,4,8,16,32,64,128))) for _ in range(24)]
        if i%3==0:
            shapes = [shapes[0]]*24
        pairs = [(k,rng.choice((2048,4096,65536)),rng.choice((1,16,128)),0,d)
                 for k,d in enumerate((2,8,32))]
        checked(shapes,pairs,budgets)


def test_packing_reaches_four_preserving_real_slots():
    budgets = [20,12,2,20,1,2]
    shapes = [(512,8)]*24
    lanes = checked(shapes,PARENTS,budgets)
    seen = []
    for lane,b in zip(lanes,budgets):
        jobs = [("joint",{"values":torch.full((1,512,8),j.slot)}) for j in lane if j.kind=="joint"]
        for _,batch in pack_fast(jobs,b):
            x = batch["values"]
            assert x.shape[0]==4 and x.numel()<=65536
            seen.extend(x[:,0,0].tolist())
    assert sorted(seen)==list(range(24))


def test_ineligible_topology_and_geometry():
    for b in ([6,6,6,6,1,1],[6,6,2,2,2,2]):
        with pytest.raises(RuntimeError,match="wide ranks"):
            balanced(MAXIMUM,PARENTS,CROP,b)
    with pytest.raises(ValueError,match="shape"):
        balanced([(8193,128)]*24,PARENTS,CROP,[6]*6)


def test_cost_simulation_reduces_bottleneck():
    # Scheduling proxy, not a claim about measured GPU seconds. Both schedules
    # use the same CPU packing rules and shape-time estimates for this fixture.
    budgets = [20,12,2,20,1,2]
    pairs = [(i,65536,n,127,d) for i,(n,d) in enumerate(((4,2),(16,8),(64,32)))]
    shapes = [(2048,128),(1024,128),(2048,64),(1024,64)]+[(512,8)]*12+[(512,1)]*8
    def bottleneck(lanes):
        totals = []
        for lane,b in zip(lanes,budgets):
            main = [shapes[j.slot] for j in lane if j.kind=="joint"]
            cost = sum(prices[0] for _,_,prices in _units(main,[b]))
            for j in lane:
                if j.kind=="pair":
                    _,t,n,_,d = pairs[j.slot]
                    cost += _pair(t,n,d,b)
                elif j.kind=="short":
                    cost += _time("short",*CROP,b)
                elif j.kind!="joint":
                    cost += _time(j.kind,*shapes[j.slot],b)
            totals.append(cost)
        return max(totals)
    assert bottleneck(checked(shapes,pairs,budgets)) < bottleneck(placement(shapes,pairs,CROP,budgets))
