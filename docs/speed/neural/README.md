# Neural baselines on one H100

The table measures two fixed inputs on a shared NVIDIA H100 PCIe 80 GB host. It measures latency only. No ground-truth labels enter the score functions. These trials do not estimate the wall clock of a full benchmark sweep.

- `summary.csv` contains the model, split, length, parameter count and timings in seconds. `timings.json` retains individual synchronized trials, per-output SHA-256, model setup, the device and PyTorch allocator peak.
- `bench.py` loads official wrappers and `HP_list.py` values. `weights.py` lists the Hugging Face sources, file lengths and SHA-256 for nine model files. Checkpoints, private paths, server tools, TSB-AD CSVs and third-party compiled libraries are excluded.

## Inputs and timing

The first 2,048 and 8,192 valid rows of one sequence per split are scored. Input SHA-256 values are enforced before dropping the last column. U is `003_NAB_id_3_WebService_tr_1362_1st_1462.csv` (one channel), M is `040_GHL_id_9_Sensor_tr_50000_1st_92001.csv` (19 channels). Methods with a separate training argument receive the first 1,362 U or 2,048 M points. In the short M case this overlaps the full timed segment, so the fixture must never be used to estimate accuracy. Seed 2024, one CPU tensor thread, TF32 off.

The clock is the wall time between two CUDA synchronizations, including score computation, model-specific post-processing and conversion to a flat CPU array. Every call must return one finite score per input point. `times[0]` is warm-up. `seconds` is the median of three subsequent trials, or a single subsequent trial where a long-running model has two entries. `setup_s` records the measured constructor/fitting region and does not consistently include imports, weight staging or lazy initialization. It should not be used to rank training time.

For wrappers exposing a separate scoring method, the harness executes the original construction and fitting statements up to the first scoring statement. It calls the scoring method on the fitted detector, including the wrapper's normalization for StreamVAE. Syntropic variants keep the Time-RCD model warm on CUDA and include reference scoring. TimeRCD-MAFT, Chronos and Lag-Llama build models inside their scoring calls, so their full wrapper calls include setup. These costs are listed separately in the mode column.

`parameters` counts unique PyTorch parameter objects of the loaded model, frozen modules included. For Syntropic the loaded Time-RCD model also holds the auxiliary reconstruction decoder. For wrappers that discard their network, the first pass records module names and parameter counts during forward and the report identifies the counted module. `cuda_parameters` describes parameter residency at counting time. Lightning returns xLSTMAD to host memory after GPU prediction, so its return-time CUDA count is zero. Pipeline preprocessing and reference caches are not neural parameters.

## Reproducing the run

Use the [TSB-AD source revision](https://github.com/TheDatumOrg/TSB-AD/tree/4df77fb55fcf71c530e8a91a38840c72f322506d). The run used a checkout containing the separate MR-TRACE contribution over this revision. Expose it on PYTHONPATH. Set BENCHMARKS to the parent of TSB-AD-U and TSB-AD-M. Put the [Time-RCD univariate file](https://huggingface.co/thu-sail-lab/Time-RCD/blob/0880420070a524efe14d7e163b34dcca90d2be1b/best_model/pretrain_checkpoint_best_uni.pth) in BENCHMARKS/author-weights. Set TSP to the parent of a weights directory containing [IBM TSPulse](https://huggingface.co/ibm-granite/granite-timeseries-tspulse-r1). Use a separate output directory per fresh rerun.

```bash
export WEIGHTS="$PWD/pretrained" OUT="$PWD/bench-results"
export USE_TF=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python weights.py tifad ve-u ve-m moment gpt2 llama timesfm chronos anlu
ln -s "$WEIGHTS/llama/lag-llama.ckpt" lag-llama.ckpt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python bench.py StreamVAE AxonAD CNN FITS LSTMAD TranAD AutoEncoder Donut OmniAnomaly USAD TimesNet
python bench.py AnomalyTransformer TiFAD TiFAD_ZS Anlu:U VETime Syntropic:U
NUMBA_DISABLE_CUDA=1 NUMBA_THREADING_LAYER=workqueue python bench.py Syntropic_MP:U
python bench.py MOMENT_ZS:U TimesFM:U xLSTMAD MOMENT_FT:U OFA
LIMIT=12 python bench.py TSPulse_ZS TSPulse_FT Chronos:U
# in the Lag-Llama environment
LIMIT=12 python bench.py Lag_Llama:U
# in a separate offline Python 3.11 environment after mounting the official TSB_AD package
python bench.py TimeRCD_MAFT:U
python countmaft.py
```

Environment notes. The Linux host used PyTorch 2.10.0+cu128 and Python 3.10. Typical package versions were NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.5.2, transformers 4.57.6, datasets 3.6.0, lightning 2.5.1, momentfm 0.1.4, timesfm 1.3.0, xlstm 2.0.4, stumpy 1.13.0, numba 0.61.2 and granite-tsfm 0.3.2. The xLSTM extension requires Ninja, nvcc and a CUDA-compatible build environment. AutoGluon uses its Chronos T5-base pipeline with a local copy of the Amazon base weights. Lag-Llama uses a separate compatible NumPy/pandas environment with [the official source](https://github.com/time-series-foundation-models/lag-llama/tree/df7531a83a19b3c6a0222d703ca9bf59ef7a6ab9) and gluonts 0.14.4. The official TimeRCD-MAFT binary requires Linux CPython 3.11. Run it with its own dependencies in a network-isolated environment. The scripts do not provision or modify a system environment.


## Compatibility and parameter accounting

The MOMENT-FT wrapper passes the input positionally, while momentfm 0.1.4 declares x_enc keyword-only. The benchmark maps the first tensor to x_enc with its masks intact. Syntropic-MP uses STUMPY's CPU stump and mass routines with Numba CUDA discovery disabled. Its neural component still runs on the H100. Lag-Llama and Syntropic-MP used NumPy 1.26.4 and pandas 2.1.4. The full Lag-Llama, Chronos and MAFT wrappers were timed as delivered, with local pretrained files. Setup and fitting inside these calls remain part of the latency.

The distinct loaded weights in MAFT consist of 37,056,387 in Time-RCD and 129,290 in the continuous-input MultiAdapterCore. The adapter count follows the published constructor with patch length 8, width 64, three scales, five epochs and window length 512. Its patch encoder is shared, so adding all child module sizes would double-count it. The benchmark passes device=cuda to the official wrapper. The Time-RCD network runs on the H100, and the official adapter ran on CPU. This measures end-to-end adaptation plus scoring. Temporary inputs, sample-specific inner-loop variables and optimizer state do not count as model weights. The fitted component and the Time-RCD backbone are combined for reporting. The sample-dependent auxiliary modules observed at runtime are listed in module_summary.

The returned model may be stochastic. Multiple output hashes identify this directly. Timings do not imply identical accuracy or throughput on a dedicated host. Run python verify.py to recompute the medians and validate both lengths by method and split.
