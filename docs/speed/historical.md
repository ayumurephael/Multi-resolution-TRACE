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
