# MR-TRACE(ZS)

[Model card](https://huggingface.co/ayumurephael/MR-TRACE-19k) · [19k checkpoint](https://github.com/ayumurephael/Multi-resolution-TRACE/releases/tag/mr-trace-19k) · [TSB-AD submission](https://github.com/thedatumorg/TSB-AD/pull/108) · [评测与复现](BENCHMARKS.md)

MR-TRACE(ZS) detects anomalies in univariate and multivariate time series with a frozen 19,000-step checkpoint pretrained on synthetic data. The same checkpoint supports event-level root cause ranking and contains 33,161,345 parameters in total.

## TSB-AD results

MR-TRACE(ZS) achieved **58.0537%** VUS-PR on TSB-AD-U and **59.8487%** on TSB-AD-M. Each file has equal weight within its split. Higher values are better for all nine metrics.

| Metric ↑ | TSB-AD-U · 350 | TSB-AD-M · 180 |
|:--|--:|--:|
| VUS-PR | **58.0537%** | **59.8487%** |
| VUS-ROC | 91.2765% | 91.8185% |
| AUC-PR | 52.4026% | 56.9420% |
| AUC-ROC | 88.7901% | 90.0529% |
| Standard-F1 | 55.0839% | 60.3929% |
| PA-F1 | 74.5610% | 79.6220% |
| Event-based-F1 | 66.1753% | 70.8824% |
| R-based-F1 | 51.7670% | 54.7347% |
| Affiliation-F | 90.6259% | 90.3621% |

[TSB-AD-U · 350 CSV rows](https://github.com/ayumurephael/TSB-AD/blob/5ede87ac45a10b3154580a6158f57c2c0774aa3d/benchmark_exp/leaderboard_results/Uni_MR-TRACE%28ZS%29.csv) · [TSB-AD-M · 180 CSV rows](https://github.com/ayumurephael/TSB-AD/blob/5ede87ac45a10b3154580a6158f57c2c0774aa3d/benchmark_exp/leaderboard_results/Multi_MR-TRACE%28ZS%29.csv)

The results use a replay of the frozen 19k logits with the submitted scoring pipeline. The official U and M runners were checked on individual series. Device and precision differences can slightly change scores.

## TimeRCD Table 1

The [17-method comparison](docs/timercd/README.md) includes all of TimeRCD Table 1, Opus 4.8 Loop and MR-TRACE(ZS). Results use four metrics and 16 sources. Download the [interactive table](docs/timercd/TimeRCD-Table1.html) or view the [one-page PDF](docs/timercd/TimeRCD-Table1.pdf).

| Dataset macro average | MR-TRACE(ZS) VUS-PR ↑ | Time-RCD, published ↑ | Opus 4.8 Loop, published ↑ |
|:--|--:|--:|--:|
| Univariate | 48.68% | 50.55% | 53.85% |
| Multivariate | 47.23% | 25.99% | 35.16% |

A [paired protocol audit](docs/timercd/paired/README.md) separates file selection, inference context, period estimation and averaging. On full recordings shared by both univariate lists (198 files), MR-TRACE trailed the Time-RCD rerun by 0.27 percentage points. On the other 152 TSB-AD-U files it led by 21.04 points. These reruns use the TSB-AD Time-RCD adapter. The table above cites the original paper values.

## Detector size and inference latency

The optimized 19k detector uses 11,773,360 parameters on U and 23,176,951 on M. The single-channel detector is 49.20% smaller. Measurements below use identical inputs on a shared H100 PCIe. Medians reflect three timed calls after warm-up and graph preparation. The two lengths use the same input series within each split.

| Input | Previous (s) ↓ | Optimized (s) ↓ | Speedup ↑ |
|:--|--:|--:|--:|
| U · 2,048 × 1 | 0.4209 | 0.1572 | 2.68× |
| U · 8,192 × 1 | 0.8147 | 0.2828 | 2.88× |
| M · 2,048 × 19 | 1.8050 | 0.5644 | 3.20× |
| M · 8,192 × 19 | 9.3003 | 3.5236 | 2.64× |

On 16 full recordings of varying lengths, total runtime including first calls fell from **66.90 s to 45.28 s** (1.48×). Two files took longer. Predictions matched point for point on all 16. A separate [530-file readout replay](docs/speed/support/README.md) preserved U and M VUS-PR to four decimal places in percent.

[Compare 60 leaderboard methods](docs/speed/README.md) · [Interactive timing table](docs/speed/index.html) · [Raw measurements](docs/speed/measurements.csv) · [Paired reproduction](docs/speed/paired/README.md)

## Run inference

Install this branch with `python -m pip install -e .`. Pass a finite `[time]` or `[time, channels]` array. The detector uses a CUDA device when available and otherwise runs on CPU.

```python
import numpy as np
from shifted_attention.evaluation.mr_trace import score

x = np.load("observations.npy", allow_pickle=False)
scores = score(x)
assert scores.shape == (len(x),)
```

The output contains one finite score per timestamp. Higher scores indicate stronger anomaly evidence.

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
