# MR-TRACE · Occupancy and root evidence

This research branch implements the joint configuration with a 256-dimensional temporal stream and a 256-dimensional relation stream. It trains **33,166,477 parameters from scratch**. The archived 19k release documented below belongs to the previous architecture. This branch has no published benchmark score.

- [Training, acceptance and recovery](launch_joint/README.md)
- [Offline replay, parent simulation and data integrity](shifted_attention/joint_data/README.md)
- [Raw views](shifted_attention/raw_views.py), [fixed-mass routing](shifted_attention/gw_srsa.py), [occupancy projection](shifted_attention/occupancy.py), [three-round evidence reader](shifted_attention/joint_rca.py)
- [Detection](shifted_attention/evaluation/occupancy.py) and [localization](shifted_attention/evaluation/joint_event.py) operate on physical observations. Use `JointConfig()` and the joint launcher. The previous `launch_trace` and `train` entry points remain available for historical comparisons.

---

## Archived release · MR-TRACE(ZS)

[Model card](https://huggingface.co/ayumurephael/MR-TRACE-19k) · [19k checkpoint](https://github.com/ayumurephael/Multi-resolution-TRACE/releases/tag/mr-trace-19k) · [TSB-AD submission](https://github.com/thedatumorg/TSB-AD/pull/108) · [评测与复现](BENCHMARKS.md)

MR-TRACE(ZS) is a zero-shot detector for multivariate time series. It uses frozen weights and requires no fine-tuning on the target dataset. It combines three temporal resolutions, cross-channel attention and a fine-resolution decoder to produce one anomaly score per timestamp. A recurrent reader also ranks candidate root causes.

The step 19,000 checkpoint contains **33,161,345 parameters** including the reconstruction head. The anomaly detection path uses **23,176,951 parameters**.

## TSB-AD-M

MR-TRACE(ZS) achieved **55.7912% VUS-PR** on the **180 multivariate evaluation series**. Each row reports the mean over files. Higher values are better for all nine metrics.

| Metric | Mean (0–1) | Mean (%) |
|:--|--:|--:|
| VUS-PR ↑ | **0.557912** | **55.7912%** |
| VUS-ROC ↑ | 0.884881 | 88.4881% |
| AUC-PR ↑ | 0.534383 | 53.4383% |
| AUC-ROC ↑ | 0.874146 | 87.4146% |
| Standard-F1 ↑ | 0.568170 | 56.8170% |
| PA-F1 ↑ | 0.730998 | 73.0998% |
| Event-based-F1 ↑ | 0.652042 | 65.2042% |
| R-based-F1 ↑ | 0.543618 | 54.3618% |
| Affiliation-F ↑ | 0.881644 | 88.1644% |

[Per-file results (CSV)](https://github.com/ayumurephael/TSB-AD/blob/2f1dde402ded4b2e8ca77703b7bd53e97c9bf102/benchmark_exp/leaderboard_results/Multi_MR-TRACE%28ZS%29.csv) · [Benchmark runner](https://github.com/ayumurephael/TSB-AD/blob/2f1dde402ded4b2e8ca77703b7bd53e97c9bf102/benchmark_exp/Run_Detector_M.py) · [Reproduction command](https://github.com/thedatumorg/TSB-AD/pull/108)

## Run inference

Install this branch with `python -m pip install -e .`. Pass a finite array with shape `[time, channels]`. The detector uses a CUDA device when available and otherwise runs on CPU.

```python
import numpy as np
from shifted_attention.evaluation.mr_trace import score

x = np.load("observations.npy", allow_pickle=False)
scores = score(x)
assert scores.shape == (len(x),)
```

Higher scores indicate stronger anomaly evidence. The detector builds six temporal views of the recording and runs the same network on overlapping windows of each view. It maps the window outputs back to the input timestamps and combines them into a single float64 vector.

The first call downloads and verifies [MR-TRACE-19k.pt](https://huggingface.co/ayumurephael/MR-TRACE-19k/resolve/cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8/MR-TRACE-19k.pt). To reuse local weights, pass `score(x, checkpoint="models/MR-TRACE-19k.pt")` or set `MR_TRACE_WEIGHTS`. The expected SHA-256 is `85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324`.

## Architecture and training

The channel router performs three differentiable majorization updates with a gain-weighted diagonal metric, a shared source redundancy penalty and an unused-mass option. The lag reader consumes the resulting source mass. Model-internal resolutions are 1, 8 and 32. The learned internal features and the outer views serve separate roles.

[Method](docs/gw-srsa/PAPER_METHOD.zh-CN.md) · [Router](docs/gw-srsa/IMPLEMENTATION_APPENDIX.zh-CN.md) · [Lag reader](docs/gw-srsa/LAG_KERNEL_APPENDIX.zh-CN.md) · [Integration](docs/gw-srsa/INTEGRATION_APPENDIX.zh-CN.md) · [Specification](docs/gw-srsa/spec.json)

## Scheduling on a shared node

Training retains a one-window microbatch. [The scheduler](shifted_attention/gw_placement.py) profiles each card by width and length, excludes untested memory envelopes, bounds cold-start outliers and assigns the longest predicted tasks first. It can place a large window's supervised and masked passes on different devices. The masks, three loss denominators and sample IDs are unchanged. Rank synchronizations use one shared optimizer step. At pilot completion, `pilot-views.json` records a check of all executed ordinals, view roles and mask fingerprints against the canonical sampler.

[Evaluation](shifted_attention/packed_validation.py) uses measured pack sizes 1, 2, 4 or 8, grouping compatible windows of one width with a small length spread. Masks exclude right padding. Synthetic selection, calibration and test run with FP32 projections and TF32 disabled. Lossless score records preserve ties for global and stratified metrics. Training retains its BF16 matmuls and FP32 accumulators. Validation, calibration and synthetic test coverage remain complete. These changes can alter floating-point reduction order. The regression suite compares packed and individual predictions, masks, denominators and aggregate outputs.

## Verify and launch v2

Use the environment below with PyTorch, Triton, pytest and the replacement 2,016,000-window release. Run at the repository root. The node script expects the research platform environment, corpus and reader cache paths defined in [gw_node.sh](launch_trace/gw_node.sh). Set `TRACE_ENV` if the platform environment file has a different location. Use one fresh artifact directory per qualification.

```bash
python3 -m pytest -q tests/test_gain_*.py
export EXPECTED_SHA="$(git rev-parse HEAD)"
test "$EXPECTED_SHA" = "$(git ls-remote origin refs/heads/Gain-Weighted-Anti-Redundancy-SRSA | cut -f1)"
export ARTIFACTS="/data1/$USER/2026-12-17/gw-srsa/$EXPECTED_SHA/fp32"
bash launch_trace/gw_node.sh qualify
# After successful qualification and inspection of the timing receipts
bash launch_trace/gw_node.sh train
```

Six H100s run 24 global windows per update. Both views of every window are evaluated. The pilot runs 8 warm-up and 96 measured updates and times validation. Admission enforces a 48-hour forecast including the training margin and evaluation. Production starts from scratch with seed 17 for 30,000 steps. Use `resume` in place of `train` only with a matching recovery checkpoint. [Production settings](launch_trace/production.py) and [execution tiles](shifted_attention/train.py) are checked against the pilot. The CPU reference in [gw_reference.py](shifted_attention/gw_reference.py) is for small numerical checks. [gw_srsa.py](shifted_attention/gw_srsa.py), [gw_mm.py](shifted_attention/gw_mm.py) and [gw_lag.py](shifted_attention/gw_lag.py) implement the training path.

---

# Earlier release · Multi-resolution TRACE v1

The instructions and counts below describe the original three-decoder baseline only.

A joint offline anomaly detector and root-variable ranker built on [TRACE](https://github.com/ayumurephael/TRACE/tree/aaf1f755388514304378f97e0ef1f16b42a48daf). The full training model has **47,044,495 parameters**. No benchmark results or weights from earlier models are attributed to this model.

[Method (中文)](docs/PAPER_METHOD.zh-CN.md) · [Implementation notes (中文)](docs/IMPLEMENTATION_APPENDIX.zh-CN.md) · [Configuration](docs/spec.json) · [Evaluation](BENCHMARKS.md)

## Computation

- The shared 32-to-256 corrected projection reads eight values, eight observation bits, eight row bits and eight statistics from the normalized native support. Each sensor contributes mean, population standard deviation, minimum, maximum, mean absolute first and second differences, median and IQR. Gaps break differences. Tail blocks retain real samples.
- Within a window, native and learned 8x and 32x views share eight SRSA layers. Two progressive fusion stages align each sensor separately. The temporal and relational streams use separate source distributions.
- Three independent point heads receive enhanced features. Their aligned logits yield mean Softplus evidence and one equivalent logit. The fine branch also conditions three rounds of ACER-GRU. Each root has a binary target. Reconstruction uses only masked native tokens.
- For TSB-AD-M, six fixed views of the entire input precede windowing. Every 2048/512 window runs the full model. Merge equivalent logits before interpolation and outer Softplus averaging.

## CPU example

```python
import torch
from shifted_attention import MultiResolutionConfig, SRSAACER

model = SRSAACER(MultiResolutionConfig()).eval()
x = torch.randn(1, 257, 4)
clock = torch.arange(257, dtype=torch.float64)[None]
with torch.inference_mode():
    out = model(x, torch.isfinite(x), clock, torch.ones(1, 4, dtype=torch.bool))
    point_scores = torch.nn.functional.softplus(out["anomaly_logits"])
    roots = out["root_logits"].sigmoid()
```

The example uses random weights. For real inputs retain the returned validity masks. Check [model tests](tests/test_mr_model.py), [training tests](tests/test_mr_training.py) and [benchmark tests](tests/test_mr_evaluation.py).

## Six H100s, one node

Install PyTorch with CUDA, the matching Triton runtime and the project test dependencies. The launcher expects an authenticated local `replacement-2016k-v2` corpus with verified manifests, a writable reader cache and an environment script. Set the environment paths for the target installation. No data, secrets or personal credentials are included.

```bash
export EXPECTED_SHA="$(git rev-parse HEAD)"
test "$EXPECTED_SHA" = "$(git ls-remote origin refs/heads/main | cut -f1)"
export ARTIFACTS="/data1/$USER/mr-trace/$EXPECTED_SHA"
bash launch_trace/mr_node.sh qualify
bash launch_trace/mr_node.sh train
```

Qualification checks the CUDA kernels, DDP gradient and replay parity, all seven channel widths, long windows, the 720,000-window placement, 8 warmup and 96 measured dual-view updates, then estimates validation and checkpoint costs. Training fails admission above 72 hours including the time reserve. Use `resume` for an interrupted admitted run with the same SHA and artifact directory.

Production starts from scratch with seed 17, 30,000 steps, global batch 24, 3,000-step warmup and cosine decay. Each global window contributes a clean and a masked view. Recovery checkpoints are taken every 1,000 steps. Joint selection uses synthetic validation at 8k, 16k, 24k and 30k. The test benchmark is outside the selection loop.
