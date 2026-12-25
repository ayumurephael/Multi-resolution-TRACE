"""Regression and resource checks for complete six-rank optimizer updates."""
from itertools import permutations
import random

import pytest

from shifted_attention.joint_step import placement


STRESS = [(8192,128)]*24
PAIRS = [(i,65536,128,127,d) for i,d in enumerate((2,8,32))]
CROP = (512,128)


def check(shapes,pairs,budgets):
    lanes = placement(shapes,pairs,CROP,budgets)
    assert lanes == placement(shapes,pairs,CROP,budgets)
    assert len(lanes)==6 and all(lanes)
    jobs = [j for lane in lanes for j in lane]
    for view in ("clean","masked"):
        assert sorted(j.slot for j in jobs if j.kind in (view,"joint"))==list(range(24))
    assert sorted(j.slot for j in jobs if j.kind=="pair")==[0,1,2]
    assert [j.slot for j in jobs if j.kind=="short"]==[0]
    for b,lane in zip(budgets,lanes):
        for j in lane:
            if j.kind=="pair":
                _,t,n,_,_ = pairs[j.slot]
                assert b>=2 or n*min(t,2048)<=32768
            elif j.kind!="short":
                t,n = shapes[j.slot]
                assert (j.kind=="joint") == (t*n<131072)
                assert t*n <= (8192*128 if b>=6 else 131072 if b>=2 else 32768)
    return lanes


def test_stress_all_rank_permutations():
    for budgets in sorted(set(permutations((6,6,6,2,2,1)))):
        lanes = check(STRESS,PAIRS,budgets)
        assert [j.kind for j in lanes[budgets.index(1)]]==["short"]
        for b,lane in zip(budgets,lanes):
            if b==2:
                assert all(j.kind=="pair" for j in lane)


def test_dispatch_boundaries_and_ties():
    budgets = [0,2,2,6,6,6]
    for t,n,first in [(256,128,0),(257,128,1),(1024,128,1),(1025,128,3)]:
        lanes = check([(t,n)]*24,PAIRS,budgets)
        # The lowest-index eligible rank wins equal-cost ties.
        # Confirm all eligible ranks receive work at each shape boundary.
        assert lanes[first][0].slot==0
        assert [r for r,lane in enumerate(lanes)
                if any(j.kind in ("joint","clean","masked") for j in lane)]==list(range(first,6))
        assert lanes[first][0].kind==("clean" if n*t>=131072 else "joint")
    for n,allowed in [(16,True),(32,False)]:
        pairs = [(i,65536,n,127,d) for i,d in enumerate((2,8,32))]
        lanes = check(STRESS,pairs,budgets)
        assert (lanes[0][0].kind=="pair")==allowed


def test_mixed_updates():
    rng = random.Random(17)
    for _ in range(200):
        budgets = rng.choice([[1,2,2,6,12,20],[2,2,2,6,6,6],[44,6,12,6,6,0]])
        rng.shuffle(budgets)
        shapes = [(rng.randrange(256,8193),rng.choice((1,4,8,16,32,64,128))) for _ in range(24)]
        pairs = [(i,rng.choice((2048,8192,65536)),rng.choice((4,16,128)),0,d)
                 for i,d in enumerate((2,8,32))]
        check(shapes,pairs,budgets)


@pytest.mark.parametrize("budgets",[[1,1,6,6,6,6],[2,2,2,2,6,6]])
def test_unsupported_layouts_do_not_issue_an_update(budgets):
    with pytest.raises(RuntimeError,match="wide ranks"):
        placement(STRESS,PAIRS,CROP,budgets)


def test_original_wide_dispatch_unchanged():
    shapes = [(2**(8+i%6),(1,4,8,16,32,64,128)[i%7]) for i in range(24)]
    pairs = [(4,65536,128,96,8),(5,8192,16,10,2),(6,2048,1,2,32)]
    lanes = placement(shapes,pairs,(64,16),[12,6,12,44,6,20])
    assert [["%s%d"%(j.kind[0],j.slot) for j in lane] for lane in lanes]==[
        ["c5"],["c17","m17","m20","j22","j12","j21","j0","p0"],
        ["m5","j6","j15","j1","p2","s0"],["c11","j10","j16","j9","j8"],
        ["j23","c4","m4","j3","j2","j14","p1"],["m11","c20","j13","j19","j18","j7"]]
