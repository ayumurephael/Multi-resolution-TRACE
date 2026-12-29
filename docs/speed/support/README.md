# MR-TRACE(ZS) · H100 support readout

The accelerated readout preserves the four-decimal percentage VUS-PR results across all **530 TSB-AD files**. The tests reuse the six pre-restoration 19k logit arrays. They isolate inference after the network.

| Split | Files | Points | Published replay VUS-PR ↑ | Candidate VUS-PR ↑ | Difference in percentage points |
|:--|--:|--:|--:|--:|--:|
| TSB-AD-U | 350 | 18,160,361 | 58.05372467% | 58.05372425% | -4.287e-07 |
| TSB-AD-M | 180 | 19,588,816 | 59.84873732% | 59.84873737% | +4.813e-08 |

## Two references

1. **Archived CPU replay.** The historical C++ scorer used fast math. Across all 37,749,177 points the largest absolute difference from this cache was 3.052e-05. We verified the data and logit hashes, then compared threshold decisions at all 250 official order statistics. The 403 files with identical decision masks have identical VUS values for fixed labels and periods. The remaining 127 files went through the official TSB-AD `generate_curve` function. VUS-PR changed numerically in 18 U and 19 M files. The largest per-file VUS-PR change was 1.481e-06 on the 0–1 scale.
2. **Original PyTorch CUDA implementation.** The separate paired check in `direct.jsonl` covers 350/350 U and 180/180 M files, or 37,749,177 points. 0 output hashes differed and 0 points differed. It covers all 37 files with a nonzero CPU-to-GPU VUS-PR difference. The direct check prioritizes files with changed VUS results. It reuses reference results only for identical CSV and logit hashes. See `duplicate_of` for repeated inputs.

A separate vectorized integration in `vus_rank.py` checks both score sets on all 530 files. At descending cutoffs each time point is positive on a suffix of thresholds. Its suffix length determines all its decisions. Reverse cumulative histograms yield the predicted counts, weighted hits and event existence values at each tolerance. This cross-check differed from the official VUS-PR or VUS-ROC values by at most 3.331e-16.

## H100 component time

| File prefix | Points × channels | Prior CUDA ms ↓ | Grouped CUDA ms ↓ | Speedup ↑ |
|:--|--:|--:|--:|--:|
| 003_NAB | 2,048 × 1 | 90.76 | 15.10 | 6.01× |
| 003_NAB | 8,192 × 1 | 94.65 | 8.39 | 11.28× |
| 003_NAB | 15,852 × 1 | 124.37 | 14.51 | 8.57× |
| 040_GHL | 2,048 × 19 | 280.03 | 13.88 | 20.18× |
| 040_GHL | 8,192 × 19 | 743.95 | 22.46 | 33.12× |
| 040_GHL | 24,579 × 19 | 1963.76 | 75.51 | 26.01× |

These are **support readout times only**. Timings include NumPy packing and alignment, GPU calculations, host transfers and output folding. They exclude checkpoint loading, the six network passes and score calibration. The inputs are prefixes of one NAB file and one GHL file. NAB ends at 15,852 points. The score for each prefix comes from the real 19k network. Each timing is a median of three synchronized wall-clock repetitions after one discarded warm-up, alternating execution order. The GPU was shared. Compilation can slow down the first request. The component timings cannot be applied as an end-to-end speedup.

The performance experiment used a pre-formatting version of the same kernel. `final.py` was used for the 530-file replay. A separate set of 59 synthetic stress cases includes short inputs, odd lengths, constant channels and noncontiguous input. All 83 microbenchmark pairs, including timing repetitions, have identical output hashes.

## What changed

* Pack active channels and rates into contiguous buffers before CUDA transfer. Each query uses keys from its own channel and rate.
* Compute eight-coordinate Euclidean distances with a direct Triton kernel, keeping the reduction order at offsets 4, 2, 1. Round the square root and square the result as in the original implementation. Disable floating-point contraction. Mask index distances below 16 pooled pairs.
* Preserve PyTorch row reductions and use separate channel blocks where key counts are not divisible by four. Preserve CPU normalization, centering, RMS, alignment and accumulation order. Bound the staging group to about one million observations.
* Keep the original path on systems without compatible Triton, outside CUDA compute capability 9.x, and above 1,048,576 time steps. The audit used NVIDIA H100 PCIe, PyTorch 2.10.0+cu128, Triton 3.6.0, one CPU thread per process for model runs and disabled TF32.

## Reproduce

Run `python test_cpu.py` to exercise the CPU fallback on eight inputs, then `python summarize.py` here to validate the released logs and regenerate `summary.json`. The snapshot contains hashes and per-file scalars, excluding raw series, private caches and model weights. A full rerun requires the official CSV data, the 19k cache and the historical replay for the CPU comparison. The file names in `manifest.json` determine each input. Change the CSV extension to NPZ when loading the frozen logit vectors. U archives use s1, s2, s4, s8, s16, s32. M archives use the same suffixes with z. The ordered float64 arrays are concatenated for their SHA-256. Historical CPU predictions are named by split plus CSV hash followed by .npy. The historical metrics JSON is an array of records with file, h, period and metrics. The official `TSB_AD/evaluation/basic_metrics.py` had SHA-256 `6996e2eaa4cfe585f97217d9748f386a92deade54db10d9945da35d3dba140e4`.

Use a Linux environment with NumPy, pandas, the matching PyTorch, Triton and TSB-AD. Choose a free H100 and point the environment variables at the corresponding input directories. Use a new output directory to avoid appending to the supplied logs. The validators reserve at most 5 GiB in the PyTorch allocator and require more than 16 GiB free at startup.

```sh
mkdir new-run
python verify.py --data "$BENCHMARKS" --u "$CACHE_U" --m "$CACHE_M" --replay "$CPU_REPLAY" --output new-run/full.jsonl --save new-run/predictions
python check_vus.py --data "$BENCHMARKS" --replay "$CPU_REPLAY" --metrics "$CPU_METRICS" --save new-run/predictions --output new-run/vus.jsonl
python vus_rank.py --data "$BENCHMARKS" --replay "$CPU_REPLAY" --metrics "$CPU_METRICS" --save new-run/predictions --output new-run/rank.jsonl
python direct.py --data "$BENCHMARKS" --u "$CACHE_U" --m "$CACHE_M" --save new-run/predictions --progress new-run/full.jsonl --priority new-run/vus.jsonl --output new-run/direct.jsonl
```

For the six timing probes only, expose the MR-TRACE model package as `shifted_attention`, export `MR_TRACE_WEIGHTS` and `BENCHMARKS`, then run `python real.py new-run/real.jsonl` and `python stress.py new-run/stress.jsonl`. The benchmark shim replaces the support callable in its own process to extract the same calibrated input for both candidates. The 19k weight SHA-256 was `85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324`.
