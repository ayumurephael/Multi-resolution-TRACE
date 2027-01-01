"""A constrained H100 may do less work, never change the batch or view weights."""
from dataclasses import asdict
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from launch_trace.geometry import measured_costs, safe_bounds, WIDTHS, LENGTHS
from launch_trace.production import admission, GAIN_RECIPE, GAIN, PROFILE
from shifted_attention.config import GainMultiResolutionConfig, TraceConfig, config_from_checkpoint
from shifted_attention.profiling import forward_flops
from shifted_attention.train import execution_config, training_config
from shifted_attention.validation import validation_shards
from shifted_attention.view_receipt import audit_update, pack_receipt, verify_resume
from shifted_attention.view_schedule import KINDS, make_plan, policy_digest
from shifted_attention.view_training import read_update


def test_gateway():
    args = SimpleNamespace(system="F", fixture=False, patch_chunk=8, source_chunk=128,
                           channel_chunk=16, time_chunk=64, architecture_id=GAIN,
                           fusion_mode="split", stream_width=256, gru_precision="fp32")
    cfg = training_config(args)
    assert cfg == GainMultiResolutionConfig()
    assert GAIN_RECIPE[:4] == ["--architecture-id", GAIN, "--fusion-mode", "split"]
    assert GAIN_RECIPE[-2:] == ["--execution-profile", PROFILE]
    runtime = execution_config(cfg, PROFILE)
    assert (runtime.lme_receivers, runtime.lme_sources, runtime.lme_positions) == (128,128,128)
    assert config_from_checkpoint(asdict(runtime)) == runtime
    assert cfg.loss_version == "trace-two-round-bce-point-bce-mask-mse-v3"
    with pytest.raises(ValueError):
        execution_config(cfg, "adaptive-lag-v1")
    for n in (1,4,128):
        flops = forward_flops(cfg, 1, 8192, n)
        assert flops["point_readout"] == forward_flops(TraceConfig(),1,8192,n)["point_readout"]
        assert flops["gw_mm_per_scale"] == (
            0 if n==1 else 6*cfg.route_slots*cfg.relation_heads*cfg.blocks*n**3)
        if n==1:
            assert flops["gw_extra_clean"] == flops["gw_extra_masked"] == 0
        else:
            assert flops["gw_extra_clean"] > flops["gw_extra_masked"] > 0


def devices():
    recs=[]
    for rank in range(6):
        rows=[]
        for t in LENGTHS:
            for n in WIDTHS:
                ok = rank != 1 or t*n <= 8192
                timing = dict(ok=ok, seconds=(9 if rank==1 else 1)*(.02+t*n/2**21))
                rows.append(dict(t=t,n=n,eval=timing,joint=timing))
        bounds = safe_bounds(rows,"joint")
        card = dict(device_uuid=f"GPU-{rank}",limits={k:bounds for k in KINDS},
                    evaluation_limits=bounds,minimum_free_mib=4096,evidence="timing")
        recs.append(dict(rows=rows,card=card))
    measured_costs(recs)
    return [r["card"] for r in recs]


def test_coverage_on_asymmetric_devices():
    cards = devices()
    assert cards[1]["train_speed"] == cards[1]["eval_speed"] == .25
    rows = np.zeros(24,dtype=[("t","<i4"),("n","<i4")])
    rows["n"] = [1,4,8,16,32,64,128,4]*3
    rows["t"] = [8192,4096,2048,1024,512,256]*4
    ids = np.arange(24)[::-1]
    cfg = GainMultiResolutionConfig()
    phase,groups = make_plan(rows,ids,cfg,cards)
    assert phase=="weighted" and all(groups)
    assert all(rows[ids[i]]["t"]*rows[ids[i]]["n"]<=8192 for i,_ in groups[1])
    assert make_plan(rows,ids,cfg,cards)==(phase,groups)
    visits=[[(i,ids[i],k,hashlib.sha256(bytes([i])).hexdigest()) for i,k in jobs] for jobs in groups]
    idx,addr = audit_update(0,ids,groups,visits,weighted=True)
    assert np.sum(addr[:,0]==addr[:,1])==18
    assert set((addr//32).ravel())==set(range(6))
    signature=policy_digest(cards)
    receipt=pack_receipt(signature,idx,addr,[4])
    assert verify_resume(receipt,signature,ids,1,24,24)==24
    shards=validation_shards(rows,ids,cards,cfg)
    assert sorted(np.concatenate(shards))==list(range(24))
    assert all(rows[i]["t"]*rows[i]["n"]<=8192 for i in shards[1])
    visits[0].pop()
    with pytest.raises(ValueError):
        audit_update(0,ids,groups,visits,weighted=True)
    rows["n"]=128
    rows["t"]=8192
    with pytest.raises(RuntimeError):
        make_plan(rows,ids,cfg,cards)


@pytest.mark.parametrize("constructor",[tuple,list])
def test_pinned_queue(constructor):
    # pin_memory maps tuples to lists, while unpinned batches arrive as tuples.
    tasks=[(constructor(("weighted",7)),"joint",dict(ordinal=torch.tensor([i]))) for i in range(7)]
    phase,kinds,batches=read_update(iter(tasks),4,True)
    assert phase=="weighted" and len(kinds)==len(batches)==7
    batches[-1]["ordinal"]+=24
    with pytest.raises(ValueError):
        read_update(iter(tasks),4,True)


def test_qualification():
    ranks=[dict(rank=i,git_commit="sha",step_wall_seconds=[3.]*96,
                allocated_mib=2000,reserved_mib=2500,uuid=str(i),tf32=False,
                views=[dict(step=s,kind="joint") for s in range(9,105)
                       for _ in range([4,2,5,5,5,3][i])]) for i in range(6)]
    receipt=dict(warmup_updates=8,measured_updates=96,first_measured_step=9,
                 last_measured_step=104,cursor=2496,start_step=0,ranks=ranks,
                 mean_seconds_per_update=2.,profile=PROFILE)
    validation=dict(sha="sha",architecture_id=GAIN,normalization_mode="slot_channel_time",
                    execution_profile=PROFILE,uuids=[f"GPU-{i}" for i in range(6)],overhead_budget_hours=10.)
    assert admission(receipt,"sha",validation)["conservative_hours"]==pytest.approx(37.5)
    with pytest.raises(RuntimeError,match="48h"):
        admission(dict(receipt,mean_seconds_per_update=5.),"sha",validation)
    ranks[1]["tf32"]=True
    with pytest.raises(ValueError):
        admission(receipt,"sha",validation)
    ranks[1]["tf32"]=False
    ranks[0]["views"].pop()
    with pytest.raises(ValueError):
        admission(receipt,"sha",validation)
