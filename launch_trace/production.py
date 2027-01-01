"""Launch from the exact published commit. Each probe starts from step zero in a fresh output."""
import argparse, json, math, os, subprocess, sys
from pathlib import Path
from shifted_attention.config import MultiResolutionConfig, TraceConfig, GainMultiResolutionConfig
from dataclasses import asdict
from shifted_attention.packed_validation import MAX_EVAL_BATCH

RECIPE=["--architecture-id","srsa-acer-gru-w256-v1","--normalization-mode","slot_channel_time","--system","F","--stream-width","256","--seed","17","--steps","30000","--warmup","3000",
        "--global-batch","24","--microbatch","1","--eval-batch","1","--workers","1","--interval","8000",
        "--recovery-interval","1000","--channel-chunk","16","--source-chunk","128","--time-chunk","64",
        "--patch-chunk","8","--checkpoint-blocks","--checkpoint-decoder","--balance-ranks",
        "--aux-reconstruction","--execution-profile","adaptive-lag-v1"]

MR_RECIPE = ["--architecture-id", MultiResolutionConfig.expected_architecture,
             "--fusion-mode", "split", *RECIPE[2:]]

GAIN = GainMultiResolutionConfig.expected_architecture
PROFILE = "gw-srsa-tiled-v2"
GAIN_RECIPE = ["--architecture-id", GAIN, "--fusion-mode", "split", *RECIPE[2:-1], PROFILE]
GAIN_RECIPE[GAIN_RECIPE.index("--eval-batch")+1] = str(MAX_EVAL_BATCH)


def admission(receipt,sha,validation):
    if receipt["measured_updates"]<50 or receipt["warmup_updates"]<5:
        raise ValueError("need at least 50 measured updates after five warmup")
    rows=receipt["ranks"]
    if {r["rank"] for r in rows}!=set(range(6)) or len(rows)!=6 or any(r["git_commit"]!=sha for r in rows):
        raise ValueError("six distinct ranks must probe the production commit")
    dt=receipt["mean_seconds_per_update"]
    gain=validation.get("architecture_id")==GAIN
    if gain:
        if (receipt.get("profile")!=PROFILE or validation.get("execution_profile")!=PROFILE
                or receipt["last_measured_step"]!=receipt["measured_updates"]+receipt["warmup_updates"]
                or receipt["first_measured_step"]!=receipt["warmup_updates"]+1):
            raise ValueError("GW profile or measured steps disagree")
        if any(r["tf32"] or "GPU-"+r["uuid"].lower().removeprefix("gpu-")!=validation["uuids"][r["rank"]]
               or any(not math.isfinite(x) or x<=0 for x in r["step_wall_seconds"]) for r in rows):
            raise ValueError("GPU identity, timing or precision disagreement")
        # Every timed update consumes exactly one clean and one masked view
        # per raw window. Per-GPU microtask counts may differ.
        from collections import Counter
        counted=Counter()
        for r in rows:
            for v in r["views"]:
                if v["kind"] not in ("joint","clean","masked"):
                    raise ValueError("unrecognized timing view")
                for k in ("clean","masked"):
                    if v["kind"] in ("joint",k):
                        counted[v["step"],k]+=1
        wanted={(step,k):24 for step in range(receipt["first_measured_step"],receipt["last_measured_step"]+1)
                for k in ("clean","masked")}
        if counted!=wanted:raise ValueError("timing dropped or repeated clean/masked views")
    if gain or validation.get("architecture_id")==MultiResolutionConfig.expected_architecture:
        if (receipt["warmup_updates"] < 8 or receipt["measured_updates"] < 96
                or receipt["start_step"] != 0 or receipt["cursor"] != 24*receipt["last_measured_step"]):
            raise ValueError("MR-TRACE requires 8+96 complete updates or more, from initialization")
        if any(len(r["step_wall_seconds"])!=receipt["measured_updates"] or
               not (0 < r["allocated_mib"] <= r["reserved_mib"]) for r in rows):
            raise ValueError("missing measured rank timing or allocator peaks")
        max_steps = [max(v) for v in zip(*(r["step_wall_seconds"] for r in rows), strict=True)]
        if any(not math.isfinite(s) or s<=0 for s in max_steps):
            raise ValueError("invalid rank time")
        dt=max(dt,math.fsum(max_steps)/len(max_steps))
    if not math.isfinite(dt) or dt<=0:raise ValueError("invalid measured speed")
    extra = validation["overhead_budget_hours"]
    if (validation["sha"] != sha or validation["normalization_mode"] != "slot_channel_time"
            or not math.isfinite(extra) or extra <= 0):
        raise ValueError("missing measured evaluation and checkpoint budget for this version")
    training = dt * 30000 / 3600
    forecast = training * 1.10 + extra
    limit=48 if gain else 72
    if forecast > limit:
        raise RuntimeError(f"{limit}h admission FAILED: {forecast:.2f}h with {dt:.4f}s/update, {extra:.2f}h overhead budget")
    return {"mean_seconds_per_step":dt,"pure_training_hours":training,"overhead_budget_hours":extra,
            "throughput_margin_fraction":.10,"conservative_hours":forecast,"limit_hours":limit}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["probe","train","resume"])
    p.add_argument("--raw-cache",type=Path)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--sha",required=True);p.add_argument("--dataset",type=Path, required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--receipt",type=Path);p.add_argument("--warmup",type=int,default=8)
    p.add_argument("--updates",type=int,default=96)
    args=p.parse_args()
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if head!=args.sha or subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip():raise RuntimeError("dirty or wrong deployment SHA")
    policy=json.loads(args.policy.read_text())
    gain=policy["architecture_id"]==GAIN
    mr=gain or policy["architecture_id"]==MultiResolutionConfig.expected_architecture
    if policy["sha"]!=head or (not mr and policy["architecture_id"]!=TraceConfig.expected_architecture) or policy.get("normalization_mode")!="slot_channel_time" or len(policy["stress"])!=6:
        raise ValueError("admission geometry receipt differs from source or device count")
    if mr and (policy.get("fusion_mode")!="split" or policy["gru_precision"]!="fp32"):
        raise ValueError("MR-TRACE production requires independent gates and FP32 GRU")
    recipe=GAIN_RECIPE if gain else MR_RECIPE if mr else RECIPE
    if gain and (policy.get("execution_profile")!=PROFILE
                 or min(policy["schedule"]["min_tasks"])<1
                 or not all(c.get("evaluation_packs") for c in policy["cards"])
                 or policy["schedule"]["canonical_sha256"]!="bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d"
                 or len(set(c["device_uuid"] for c in policy["cards"]))!=6):
        raise ValueError("unqualified gain-weighted workload")
    if policy["schedule"]["updates"] != 30000 or policy["schedule"]["windows"] != 720000 or policy["eval_batch"] != (MAX_EVAL_BATCH if gain else 1):
        raise ValueError("policy lacks complete seed-17/30k shape coverage")
    if os.getenv("GRU_PRECISION", policy["gru_precision"]) != policy["gru_precision"]:
        raise ValueError("requested precision differs from measured policy")
    if json.loads((args.dataset/"train/_SUCCESS").read_text())["training_edition"]!="replacement-2016k-v2":
        raise ValueError("wrong corpus")
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONUNBUFFERED="1",
             PYTHONDONTWRITEBYTECODE="1",CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=",".join(c["device_uuid"] for c in policy["cards"]))
    cmd=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=6","-m","shifted_attention.train",
         "--dataset",str(args.dataset),"--output",str(args.output),*recipe,"--gru-precision",policy["gru_precision"],"--view-policy",str(args.policy),
         "--activation-extra-gib",*map(str,policy["activation_extra_gib"])]
    if gain:
        if not args.raw_cache:
            raise ValueError("TRACE requires the signed raw replay cache")
        cmd.extend(["--raw-cache",str(args.raw_cache),"--defer-final-evaluation"])
    if args.mode=="probe":
        cmd.extend(["--throughput-warmup",str(args.warmup),"--throughput-updates",str(args.updates)])
    else:
        if args.receipt is None:raise ValueError("timing receipt required")
        probe_run=json.loads((args.receipt.parent/"run.json").read_text())
        measured=probe_run["plan"]
        if (measured["model_config"].get("architecture_id") != policy["architecture_id"] or measured["model_config"].get("gru_precision") != policy["gru_precision"] or measured["view_policy"]!=policy or measured["model_config"].get("normalization_mode")!="slot_channel_time" or measured["world_size"]!=6 or measured["global_batch"]!=24
                or measured["steps"]!=30000 or not measured["aux_reconstruction"]):
            raise ValueError("timing receipt was not collected with the admitted dual-view recipe")
        qroot=args.policy.parent
        reports = [qroot/"ddp.json", qroot/"kernel-gpu.json",
                   *(qroot/"heads"/f"head-bf16-rank-{r}.json" for r in range(6))]
        for path in reports:
            result = json.loads(path.read_text())
            if path.name != "kernel-gpu.json" and (result.get("architecture_id") != policy["architecture_id"] or result.get("gru_precision") != policy["gru_precision"]):
                raise ValueError(f"Missing TRACE architecture/precision in {path}")
            if not result["passed"] or result.get("normalization_mode") != "slot_channel_time":
                raise ValueError(f"Missing dual-axis qualification in {path}")
        validation = json.loads((qroot/"validation-timing.json").read_text())
        if gain:
            from shifted_attention.train import execution_config
            from shifted_attention.view_schedule import policy_digest
            lme=[json.loads(s) for s in (qroot/"lme-gpu.jsonl").read_text().splitlines() if s.strip()]
            if (not lme or lme[-1].get("status")!="all checks passed"
                    or not any(row.get("parity")=="pass" and row["shape"][3:5]==[1024,128] for row in lme)):
                raise ValueError("require full-shape LME forward/VJP parity")
            audit=json.loads((args.receipt.parent/"pilot-views.json").read_text())
            expected=json.loads(args.receipt.read_text())["last_measured_step"]
            if (audit["sha"]!=head or audit["steps"]!=expected
                    or any(audit[k]!=expected*24 for k in ("clean","masked","windows"))
                    or audit["policy"]!=policy_digest(policy["cards"])):
                raise ValueError("pilot failed view identity or mask audit")
            cfg=GainMultiResolutionConfig()
            if (validation.get("evaluation_precision")!="fp32" or measured["model_config"]!=asdict(cfg)
                    or measured.get("execution_model_config")!=asdict(execution_config(cfg,PROFILE))
                    or measured["execution_profile"]!=PROFILE
                    or measured["warmup_steps"]!=3000 or measured["checkpoint_interval"]!=8000
                    or measured["recovery_interval"]!=1000 or measured.get("selection_windows") is not None
                    or not measured.get("defer_final_evaluation") or not measured["balance_ranks"]
                    or probe_run["contract"]["raw_replay"]["validation"]!=validation["raw_hashes"]
                    or validation["selection_passes"] != 4 or validation["synthetic_test_passes"] != 0
                    or measured["activation_extra_gib_by_rank"]!=policy["activation_extra_gib"]
                    or probe_run["contract"]["loss_version"]!=cfg.loss_version
                    or probe_run["contract"]["dataset"][0]!=policy["train_manifest"]
                    or probe_run["contract"]["dataset"][1]!=validation["validation_manifest"]
                    or probe_run["versions"]["git_commit"]!=head):
                raise ValueError("unmatched GW-SRSA recipe, architecture or execution profile")
        if mr and (validation.get("fusion_mode")!="split" or measured["model_config"].get("fusion_mode")!="split"
                   or measured["model_config"].get("token_input_features")!=32
                   or probe_run["contract"]["loss_denominators"][0]!="eligible_known_seen_channels"
                   or probe_run["contract"]["seed"] != 17 or measured["microbatch"]!=1
                   or probe_run["model_parameters"] != (33_161_347 if gain else 47_044_495)):
            raise ValueError("stale MR-TRACE workload or training contract")
        if (validation.get("gru_precision") != policy["gru_precision"] or validation.get("uuids") != [c["device_uuid"] for c in policy["cards"]]
                or validation.get("world_size") != 6 or validation.get("eval_batch") != policy["eval_batch"]
                or validation.get("workers") != 1 or validation.get("architecture_id") != policy["architecture_id"]):
            raise ValueError("evaluation timing does not match the production workload")
        decision=admission(json.loads(args.receipt.read_text()),head,validation)
        print(json.dumps({"admission":decision}),flush=True)
        if args.mode=="train" and args.output.exists():raise FileExistsError(args.output)
        if args.mode=="resume":
            if not (args.output/"latest.pt").is_file():raise FileNotFoundError("no checkpoint")
            cmd.append("--resume")
        args.output.mkdir(exist_ok=True,parents=True)
        (args.output/"admission.json").write_text(json.dumps(dict(**decision,sha=head,command=cmd,
            policy=str(args.policy),measurement=str(args.receipt)),indent=2))
        cmd=["flock","-n",str(args.output/".training.lock"),*cmd]
    os.execvpe(cmd[0],cmd,env)
if __name__=="__main__":main()
