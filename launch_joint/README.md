# Joint MR-TRACE · six-card training

## Model and inputs

Use a native PyTorch `SRSAACER(JointConfig())`. The architecture key is `mrtrace-occupancy-research-v1`. Its state is incompatible with the previous 19k archive. The five training terms are root BCE averaged over three supervised rounds, point BCE, masked scalar MSE, one quarter of the mean of three same-parent occupancy losses and one quarter of a short-segment root BCE. Each of the first three terms uses its own global eligible coordinate count. A paired target with no known points contributes a connected zero. The model sees no labels at its inputs.

1. Raw physical values are float64 before any preprocessing. Use boolean observation, channel and row masks with actual timestamps. `raw_views.py` subtracts an observed origin before scale estimation. Its homogeneous IQR and RMS floor, clip and explicit constant cases apply inside each view. Masked inputs recompute statistics from visible coordinates only. The clean and masked encoders can share an execution batch, never a token or a reduction across examples.
2. Internal resolutions 1, 8 and 32 retain their own positional supports. Only the fine grid has a point head. The external detector evaluates rates 1, 2, 4, 8, 16 and 32. The aligned coarse windows are chosen from global tile coordinates. `occupancy.py` uses a bounded logit, seven gate features and a 40-iteration float64 bisection with a first-order implicit gradient. Each of the five paired projections preserves its gated mean over the valid points of a block. `evaluation/occupancy.py` combines them on the original time axis. This protocol does not apply filewise score calibration or a dilated maximum.
3. `gw_srsa.redistribute` corrects the original three-step MM weights with a supported affinity residual and a centered key Gram penalty. Each row keeps its old total non-null mass. Set `MRTRACE_ROUTE_REFERENCE=1` in a separate development process to compare with the native FP32 reference. The production script uses the verified accelerated kernel.
4. `joint_rca.py` preserves competition strength after temporal normalization. The two-stream receiver interpolates pre/post-ATF states according to support. Evidence uses the enhanced features. Three GRU rounds share parameters and return `root_round_logits[B,3,N]`. `return_blocks=True` exposes `root_blocks[B,3,N,P]`. Rank by `root_prob` with `root_valid`. For timestamped evaluation use `shifted_attention.evaluation.occupancy.Predictor` and its `detect` and `localize` methods. All real-event windows, candidate masks and reference boundaries must be supplied through the event protocol.

## Frozen schedule

See the [cache instructions](../shifted_attention/joint_data/README.md). Plan version 1, seed 17. Generator commit `3b31e5a33301e04f8606b601302814d08711d55e`. The 2,016,000-record old release supplies 720,000 distinct main records in canonical order for 30,000 updates. Each main record has a clean and a masked view. Its ID and canonical channel determine the CPU mask draws. There are 8,400 independent training parents, 90,000 pairs, 30,000 short crops and 1,400 independent validation parents. The old validation selection half contains 168,000 windows. The blind split stays out of model selection.

| Seed 17 object | SHA-256 |
|---|---|
| Main index order, little-endian uint32 | `bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d` |
| Ordered ASCII window IDs with final newlines | `02968b53ef27f302618368a5b890c1234496e8d9c4563dbf7e1dcd0aecfaee0a` |
| 90,000 seven-column pair rows, little-endian int64 | `b3c2ed67d6190b289931b00a7b20462c88da1546719f29b0c82380c3a7ec0b59` |

The published cache binds the three input manifests, the raw observations, the short labels, the parent records and all schedules. It checks the generator, old sample order, on-disk receipt hashes, crop coverage and ancestor separation. A partial cache cannot pass as a full release.

## Execution

Use Linux, Python 3.10, PyTorch 2.10.0+cu128, Triton 3.6.0 and NumPy 2.2.6 with the pinned generator's dependencies. Deploy a clean checkout after pushing the commit and verifying the branch SHA. Run the launcher with Bash. The defaults in `node.sh` point to the original cluster layout. Override `ROOT`, `GEN`, `OLD` and `CACHE` on other hosts. Use a distinct output directory for every new deployment.

```bash
export VERIFIED_SHA="$(git rev-parse HEAD)"
git status --porcelain
bash launch_joint/node.sh fast48
```

The launcher uses one exclusive lock and six visible H100 devices. It requires both sealed manifests and starts the CUDA regression suite as soon as one card has 16 GiB free. It polls the six GPUs every three seconds. Once eligible, it checks a packed six-rank update against an unpacked single-rank reference. It logs the placement of every pilot update and the slowest synchronized rank time. The initial allocation requires six cards with at least 13.5 GiB free, including five with 16 GiB and three with 22 GiB. After NCCL initialization, ranks with at least 20.5 GiB can receive full 8192 × 128 windows. Ranks with 14.5–20.5 GiB can receive up to 131072 main grid cells and any paired example. Other ranks require at least 12 GiB, take main windows up to 32768 cells, and process paired examples only if each view fits 32768 cells. The crop fits every rank. Each rank receives real work even in the maximum stress update. The allocator has a separate cap per rank. Admission requires at least 8 GiB remaining on every GPU at peak.

The original 24-window order and mask draws are fixed before execution. Up to four compatible small joint windows on a rank can share a batch. The clean and masked branches together use at most 131072 grid cells when packed. The scheduler estimates rematerialization and attention costs by shape. It assigns indivisible pairs and a single crop after comparing two main-window placements. Right padding is invisible to attention and excluded from all three main loss denominators. BF16 reduction order can change. Validation distributes whole examples by shape and reduces globally over the same development IDs. The pilot records the budget of each rank. The single torchrun group retains the same rank mapping from equivalence testing through qualification and production. It rebuilds model and optimizer state between stages. Validation assigns batches by actual window-call counts and grid size.

After eight warm-ups, each section starts from the same random initialization with a fresh AdamW and the learning rates of steps 1–32, 14985–15016 or 29969–30000. The stress update uses 24 complete 8192×128 windows, three 65536×128 parents and a short crop. No pilot weight enters production. Both full train and validation seals are mandatory for the second stage. It measures a complete validation pass, checkpoint write and exact optimizer/model round trip. The forecast uses

```text
hours = 1.10 * 30000 * mean_step_seconds / 3600
      + max(8.45, (4 * root_validation_seconds + 30 * save_seconds) / 3600)
      + 4 * parent_validation_seconds / 3600
```

The fast48 launcher fixes MRTRACE_FINISH_STEPS=0, MRTRACE_FAST48=1. It rejects forecasts above 48 hours or insufficient GPU headroom, and retries only before a formal run exists. Improved memory can trigger immediate requalification. With unchanged telemetry it backs off for an hour. An unexpected failure stops the supervisor for inspection.

The 48-hour limit starts with production/run.json. It includes validation and checkpointing. Training pauses with a snapshot near 47.9 hours, or before a selection pass likely to exceed the deadline. The supervisor and individual worker timers provide independent cutoffs even if validation stalls. A pause is incomplete. Only production/complete.json establishes completion of the 30,000 steps. Time spent waiting and qualifying is recorded separately.

The base optimizer is fused AdamW with betas (0.9,0.95), epsilon 1e-8, matrix decay 0.05, gradient clipping at 1 and 3,000 linear warm-up steps to 3e-4 followed by cosine decay to 3e-5. BF16 autocast keeps critical routing and recurrent reductions in FP32 and the occupancy root solver in FP64. TF32 is disabled.

## Outputs and recovery

`OUT` defaults to `$ROOT/runs/$VERIFIED_SHA`. The launcher writes `launch.log` when redirected by the deployment command. Follow `current-attempt/worker.log` for worker output. In each `attempt-NNN` directory review `equivalence.json`, `progress.jsonl`, `timing.json` and `admission.json`. A refusal due to step time yields `not_admitted.json`. The production directory contains `run.json`, the placement ledger, `progress.jsonl`, numbered checkpoints every 1,000 updates and `last.pt`. At steps 8000, 16000, 24000 and 30000, the runner averages per-window root AP on rankable validation examples and pooled known-point AP on whole validation parents with equal weights. Only strict improvement replaces `best.pt`. The final state is `complete.json`.

Resume a failed formal run only with time left under its original deadline, matching GPU capacity and no active launcher. Use the original attempt directory and GPU order. The run binds data manifests, optimizer, CUDA and CPU RNGs, schedule position, execution profile and commit. Never substitute an unsigned checkpoint or a diagnostic probe.

```bash
export OUT="$ROOT/runs/$VERIFIED_SHA/current-attempt"
export MRTRACE_FAST48=1 MRTRACE_FINISH_STEPS=0
export MRTRACE_RESTORE_ORDER="$(python3 -c 'import json,os; print(json.load(open(os.environ["OUT"]+"/production/run.json"))["contract"]["visible_devices"])')"
bash launch_joint/node.sh train --resume "$OUT/production/last.pt"
```
