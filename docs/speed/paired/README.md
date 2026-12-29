# H100 inference regression suite

Run from a clean output directory on a CUDA-capable Linux host. The reference is the MR-TRACE(ZS) implementation in the TSB-AD submission at 5ede87ac45a10b3154580a6158f57c2c0774aa3d. The candidate is this repository's installed detector. Both use the original 19k checkpoint with SHA-256 85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324. The recorded host ran PyTorch 2.10.0+cu128 on a shared NVIDIA H100 PCIe 80 GB. The PyTorch allocation limit was 10 GiB.

Set `BENCHMARKS` to the parent of TSB-AD-U/ and TSB-AD-M/, `MR_TRACE_WEIGHTS` to the 19k file, and SUITE to the absolute path of this directory. Install this repository with benchmark dependencies and use the reference checkout for TSB_AD.

```bash
git clone https://github.com/ayumurephael/TSB-AD.git
git -C TSB-AD checkout 5ede87ac45a10b3154580a6158f57c2c0774aa3d
export PYTHONPATH="$PWD/TSB-AD"
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir repeat
cd repeat
python "$SUITE/final_bench.py" speed4.jsonl
python "$SUITE/cases4.py"
python "$SUITE/mixed.py" mixed.jsonl
```

- [Fixed shapes](speed4.jsonl). The order alternates by call. Per geometry, iterations 0 and 1 include first-use and graph preparation, 2–4 are the paired steady-state timings, and 5 reverses the input. Graphs retain operations and allocated buffers only. The first short shape uses eager inference. Replays replace the complete input and verify the first capture against the eager result. The memory column is a running maximum of reserved MiB for both models together.
- [Shape sweep](cases4.jsonl). Seed 123, 100 normalized-input probes, including batch sizes above one, partial patches, a constant channel, 1–128 channels and 9–2,048 samples. These compare raw network outputs. The discarded decoder-batching prototype changed one score by 0.015625 on the 2,041 × 7 input. Both final paths keep identical decoder tiling.
- [Mixed recordings](mixed.jsonl). First use included, fresh process, inputs processed once per implementation with alternating order. At most one detector per input family is resident for each version. All 16 output vectors matched. The first NAB recording and the first SMAP recording were slower. The first version called on a cold process can bear initialization costs.
- [Readout replay](../support/README.md). Uses recorded backbone logits for all 530 files. This is separate from the end-to-end timing experiment.

The two lengths were measured for each eligible leaderboard entry. Rebuild the tables in the parent directory with `python inventory.py --checkout /path/to/TSB-AD --timing traditional/summary.csv neural/summary.csv timings.jsonl` and `python build_speed.py`. The leaderboard snapshot is pinned to the 4df77fb upstream content. The original speed study remains available in [historical.md](../historical.md).
