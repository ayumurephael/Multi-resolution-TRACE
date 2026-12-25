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
bash launch_joint/finish_30000.sh auto
```

The launcher uses one exclusive lock and six visible H100 devices. It waits for the pilot marker, checks the CUDA/reference kernels and compares a packed six-rank update to an unpacked single-rank reference. It logs the placement of every pilot update and the slowest synchronized rank time. The initial allocation requires six cards with at least 13.5 GiB free, including five with 16 GiB and three with 22 GiB. After NCCL initialization, ranks with at least 20.5 GiB can receive full 8192 × 128 windows. Ranks with 14.5–20.5 GiB can receive up to 131072 main grid cells and any paired example. Other ranks require at least 12 GiB, take main windows up to 32768 cells, and process paired examples only if each view fits 32768 cells. The crop fits every rank. Each rank receives real work even in the maximum stress update. The allocator has a separate cap per rank. Admission requires at least 8 GiB remaining on every GPU at peak.

The original 24-window order and mask draws are fixed before execution. Two compatible small joint windows on a rank can share a batch. Right padding is invisible to attention and excluded from all three main loss denominators. BF16 reduction order can change. Validation distributes whole examples by shape and reduces globally over the same development IDs. The pilot records the budget of each rank. Qualification and training wait for corresponding capacity at those same ranks.

After eight warm-ups, each section starts from the same random initialization with a fresh AdamW and the learning rates of steps 1–32, 14985–15016 or 29969–30000. The stress update uses 24 complete 8192×128 windows, three 65536×128 parents and a short crop. No pilot weight enters production. Both full train and validation seals are mandatory for the second stage. It measures a complete validation pass, checkpoint write and exact optimizer/model round trip. The forecast uses

```text
hours = 1.10 * 30000 * mean_step_seconds / 3600
      + max(8.45, (4 * root_validation_seconds + 30 * save_seconds) / 3600)
      + 4 * parent_validation_seconds / 3600
```

The full-schedule launcher sets `MRTRACE_FINISH_STEPS=1` and records `duration_policy=finish_30000`. A forecast above 48 hours sets `over_48h` and the run continues to 30,000 updates. Inadequate headroom, nonfinite gradients, missing data, an altered SHA or an incompatible checkpoint still prevent production. The lower-level `node.sh` defaults to a separate time-limited policy that rejects forecasts above 48 hours and uses a wall timeout. Keep the same policy when resuming.

`probe` is an isolated diagnostic on complete selected updates. It cannot issue admission. `verify`, `pilot`, `qualify` and `train` can be called individually from the same checkout with the same paths. The training process requires the exact corresponding admission. The base optimizer is fused AdamW with betas (0.9,0.95), epsilon 1e-8, matrix decay 0.05, gradient clipping at 1 and 3,000 linear warm-up steps to 3e-4 followed by cosine decay to 3e-5. BF16 autocast keeps critical routing and recurrent reductions in FP32 and the occupancy root solver in FP64. TF32 is disabled.

## Outputs and recovery

`OUT` defaults to `$ROOT/runs/$VERIFIED_SHA`. Review `equivalence.json`, `progress.jsonl`, `timing.json` and `admission.json`. A refusal due to step time yields `not_admitted.json`. The production directory contains `run.json`, the placement ledger, `progress.jsonl`, numbered checkpoints every 1,000 updates and `last.pt`. At steps 8000, 16000, 24000 and 30000, the runner averages per-window root AP on rankable validation examples and pooled known-point AP on whole validation parents with equal weights. Only strict improvement replaces `best.pt`. The final state is `complete.json`.

To resume the full run, set the same environment and use `bash launch_joint/finish_30000.sh train --resume "$OUT/production/last.pt"`. The run binds manifests, optimizer, CUDA and CPU RNGs, every rank's schedule position, execution profile, and commit. Never substitute an unsigned third-party checkpoint, a diagnostic probe, or an earlier model. Do not use the development selection data to choose per-file test-time rules.
