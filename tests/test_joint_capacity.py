from launch_joint.capacity import ready
from shifted_attention.joint_runtime import schedule_budget
from shifted_attention.joint_runtime import certify, finish_steps


def test_exact_placement_and_peak_constraints():
    free = [40,39,16.3,40,14,18]
    assert ready(free)
    assert not ready([40,39,15,40,14,18])
    assert not ready([40,39,16,21,14,18])
    assert not ready([40,39,16,40,13,18])
    assert not ready([40]*5)
    assert [schedule_budget(x-1) for x in free] == [20,20,2,20,1,2]
    timing = dict(budgets=[20,20,2,20,1,2],
                  peaks=[dict(rank=r,reserved_gib=g) for r,g in enumerate([18,20,5.6,21,3,6])])
    assert ready(free,timing)
    assert not ready([40,39,14,40,18,18],timing)
    assert not ready(free,timing,dict(cards=[dict(rank=4,reserved_gib=5)]))


def test_duration_override_changes_only_wall_clock(monkeypatch):
    monkeypatch.delenv("MRTRACE_FINISH_STEPS",raising=False)
    assert not finish_steps()
    x=[6.]*96
    metrics=dict(root_windows=168000,parent_records=1400,point_ap=.42,root_map=.22,
                 score=.32,root_seconds=1800.,point_seconds=600.)
    cards=[dict(rank=i,free_gib=10.,reserved_gib=4.,allocated_gib=3.) for i in range(6)]
    old=certify(x,cards,metrics,5.)
    monkeypatch.setenv("MRTRACE_FINISH_STEPS","1")
    assert finish_steps()
    new=certify(x,cards,metrics,5.,finish=finish_steps())
    assert not old["passed"] and new["passed"] and new["over_48h"]
    assert old["hours"]==new["hours"]>48
    cards[2]["free_gib"]=7.99
    assert not certify(x,cards,metrics,5.,finish=True)["passed"]
