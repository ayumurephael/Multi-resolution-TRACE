# Inference measurements

## Detector size and inference latency

Times are median seconds per input over three timed runs after warm-up on one shared NVIDIA H100 PCIe. U has one channel and M has 19. Columns give sequence lengths in samples. Counts cover the anomaly detection path.

| Detector | U params | M params | U 2,048 ↓ | U 8,192 ↓ | M 2,048 ↓ | M 8,192 ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| MR-TRACE(ZS) | 11,773,360 | 23,176,951 | 0.2777 | 0.4634 | 1.1724 | 5.5320 |
| SRSA | 22,413,505 | 22,413,505 | 0.1514 | 0.3965 | 0.4619 | 4.6179 |
| Time-RCD | 35,742,594 | 35,742,722 | 0.0154 | 0.0156 | 0.0659 | 0.6956 |

The univariate MR-TRACE detector uses **49.20% fewer parameters** than the multivariate detector. Time-RCD and SRSA were faster in all four timing tests. These are measurements on two development series. Full-split latencies can differ.

### Reproduction

[Raw timing records](timings.jsonl) include one warm-up and three measured calls per detector and shape. All four calls for each detector and shape returned identical score hashes. Each timed call starts with a host array and ends with the complete host score vector. It includes detector preprocessing, GPU execution, transfers and final scoring. The run excluded file I/O, loading weights and computing ground-truth metrics. Execution order rotated and CUDA synchronized at both ends. The GPU was shared, so machine load can affect the results.

The inputs are the first 2,048 and 8,192 cleaned rows of `003_NAB` and `040_GHL`. The script checks both source hashes. All models ran with the [same TSB-AD checkout](https://github.com/ayumurephael/TSB-AD/tree/5ede87ac45a10b3154580a6158f57c2c0774aa3d/TSB_AD/models) using PyTorch 2.10.0+cu128, TF32 disabled and a 20 GiB allocator cap. Use the [Time-RCD checkpoints](https://huggingface.co/thu-sail-lab/Time-RCD/tree/main/best_model) with the state-dict names expected by the TSB-AD implementation. The benchmark root contains `TSB-AD-U/` and `TSB-AD-M/`. Run from this directory with a fresh output path.

```bash
git clone https://github.com/ayumurephael/TSB-AD.git
git -C TSB-AD checkout 5ede87ac45a10b3154580a6158f57c2c0774aa3d
export PYTHONPATH="$PWD/TSB-AD"
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python bench_h100.py --benchmarks /path/to/benchmarks --time-rcd-u /path/to/pretrain_checkpoint_best_uni.pth --time-rcd-m /path/to/tsb-multi-strict.pth --out new-timings.jsonl
```

The raw `parameters` field counts loaded parameters. Time-RCD loads 1,313,793 additional reconstruction parameters excluded from the detector comparison. SRSA uses the same weights on both shapes. Its U timing is a local comparison.

### Earlier execution studies

| Scope | Reported speedup | Scope of comparison |
|:--|--:|:--|
| Univariate detector | 1.33–2.01× | Four U recordings against the multivariate execution path |
| Multivariate affinity grouping | 1.26–3.26× | One TAO recording and two 12,288-point prefixes |
| Local RCA receiver | 4.85× | Receiver only, CPU, 512 points × 8 channels. About 1.21× for the complete event call |

These measurements compare execution paths within earlier versions of MR-TRACE. The speedups cannot be multiplied or applied to the complete detector times above. The local RCA mode requires a known event and ranks channels. Its output is distinct from a calibrated alarm probability.

## Published TSB-AD baselines

The [official leaderboard](https://thedatumorg.github.io/TSB-AD/#leaderboard) ranks models by VUS-PR. This comparison uses [upstream submissions at 4df77fb](https://github.com/TheDatumOrg/TSB-AD/tree/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/leaderboard_results). Each time is the arithmetic mean of the submitted `Time` column in seconds per file. The U and M splits contain 350 and 180 files respectively. Every included file list matches the corresponding official evaluation manifest.

| Model | U detector parameters | M detector parameters | U s/file ↓ | M s/file ↓ | Timing context |
|---|---:|---:|---:|---:|---|
| [Time-RCD](https://github.com/TheDatumOrg/TSB-AD/pull/58) | 35,742,594 | 35,742,722 | — | — | Neither CSV includes time |
| [SRSA](https://github.com/TheDatumOrg/TSB-AD/pull/93) | — | 22,413,505 | — | 174.3464 | A100, M submission only |
| [TiFAD (ZS)](https://github.com/TheDatumOrg/TSB-AD/pull/94) | — | — | 0.5167 | 12.9493 | Zero-shot, approximately 8M total parameters |
| [VETime](https://github.com/TheDatumOrg/TSB-AD/pull/105) | — | — | 0.4295 | 3.3361 | Zero-shot |
| [TiFAD](https://github.com/TheDatumOrg/TSB-AD/pull/94) | — | — | 3.7038 | 18.0902 | Uses a training prefix |
| [xLSTMAD](https://github.com/TheDatumOrg/TSB-AD/pull/53) | — | — | 37.6298 | 179.0849 | Includes per-file training |

A dash means that a value is unavailable or the exact detector count was not verified. Timing includes work in the detector call. Submission hardware, loading and training costs differ. Only SRSA hardware was confirmed from the cited benchmark materials. Cross-submission runtime ratios would be misleading.

[Time-RCD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/Time_RCD.py) loads 37,056,387 parameters for U and 37,056,515 for M, excluding the 256-element rotary buffer. Its scoring path omits 1,313,793 reconstruction parameters. [SRSA](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/README.md) has 29,509,059 total parameters. [TiFAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/TiFAD.py) reports an approximate model size.

[Source CSV links, digests and medians](upstream_times.csv) · [Rebuild script](upstream_comparison.py)

Run `python upstream_comparison.py /path/to/TSB-AD` with the upstream commit available locally. To verify counts from checkpoint tensors without a forward pass, append `--weights /path/to/checkpoints` with both [Time-RCD files](https://huggingface.co/thu-sail-lab/Time-RCD/tree/main/best_model) and the [SRSA checkpoint](https://huggingface.co/ayumurephael/SRSA-256-step16000) in the same directory.
