#!/usr/bin/env bash
# Reproduce the independent timing series using one Linux CPU host and one H100.
# Use disjoint environments. Do not run opaque plugins outside an isolated runner.
set -euo pipefail
: "$BENCHMARKS" "$TSB_CHECKOUT" "$HYDRA_CHECKOUT" "$PY_COMPAT" "$PY_DEFAULT" "$GPU"
test "$(git -C "$TSB_CHECKOUT" rev-parse HEAD)" = "5ede87ac45a10b3154580a6158f57c2c0774aa3d"
test "$(git -C "$HYDRA_CHECKOUT" rev-parse HEAD)" = "5f76abee37833eed0365c2da69f1afc2d22ef0ab"
export PYTHONPATH="$TSB_CHECKOUT:$HYDRA_CHECKOUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
work=$(mktemp -d ./recheck.XXXXXXXX)
echo "$work"
cp *.py "$work"/
cd "$work"
mkdir -p raw/topo-out raw/verity-out
export CUDA_VISIBLE_DEVICES=""
for group in classic fitted; do
  "$PY_COMPAT" bench_classical.py --group "$group" --benchmarks "$BENCHMARKS" --out "raw/$group-compat.jsonl"
done
for method in SAND KShapeAD;do
  "$PY_COMPAT" bench_classical.py --group stumpy --methods "$method" --benchmarks "$BENCHMARKS" --out "raw/$method-compat.jsonl"
done
"$PY_COMPAT" state_probe.py --benchmarks "$BENCHMARKS" --out states.json
for mode in exact approx;do
  "$PY_COMPAT" bench_hydra.py --mode "$mode" --benchmarks "$BENCHMARKS" --out "raw/hydra-$mode.jsonl"
done
for group in geom grav eif;do
  "$PY_DEFAULT" bench_classical.py --group "$group" --benchmarks "$BENCHMARKS" --out "raw/$group.jsonl"
done
"$PY_DEFAULT" bench_classical.py --group stumpy --methods MatrixProfile --benchmarks "$BENCHMARKS" --out raw/stumpy2.jsonl
CUDA_VISIBLE_DEVICES="$GPU" "$PY_DEFAULT" bench_classical.py --group dists --benchmarks "$BENCHMARKS" --out raw/dists.jsonl
CUDA_VISIBLE_DEVICES="$GPU" "$PY_DEFAULT" repeat_dual.py --benchmarks "$BENCHMARKS" --out repeat_dual.json
echo "Open implementations complete. See README for the two isolated binary jobs and aggregation."
