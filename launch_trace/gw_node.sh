#!/usr/bin/env bash
# Single-node entry point. No weights, optimizer or cursor are carried from the pilot.
set -euo pipefail
: "${EXPECTED_SHA:?set verified Multi-resolution-TRACE GitHub SHA}"
: "${ARTIFACTS:?choose a fresh absolute run directory per build}"
[[ "$ARTIFACTS" == /* ]]
[[ "$(git rev-parse HEAD)" == "$EXPECTED_SHA" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
source "${TRACE_ENV:-$HOME/2026-11-26/research-platform/env.sh}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export RAW_CACHE="/data1/${USER}/2026-12-24/joint"
export SRSA_INDEX_CACHE="$RAW_CACHE/old-index"
export CORPUS=/data1/${USER}/2026-12-04/release-2016k-data-generator
export GRU_PRECISION=fp32 NVIDIA_TF32_OVERRIDE=0
mkdir -p "$ARTIFACTS"
exec 9>"$ARTIFACTS/launch.lock"
flock -n 9 || { echo "Another process owns this launch"; exit 1; }
world=(python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m)
arch=(--architecture-id mr-trace-w256-atf-gw-srsa-rca2-v3 --gru-precision fp32)
production=(--raw-cache "$RAW_CACHE" --sha "$EXPECTED_SHA" --policy "$ARTIFACTS/geometry.json" --dataset "$CORPUS")

qualify() {
    CUDA_VISIBLE_DEVICES=3 python3 -m pytest -q -p no:cacheprovider tests/test_mr_model.py tests/test_mr_training.py tests/test_gain_model*.py tests/test_gain_train*.py tests/test_gain_fast_scores.py tests/test_gain_placement.py tests/test_gain_operator.py tests/test_gain_lag*.py tests/test_gain_e2e.py tests/test_trace_*.py
    CUDA_VISIBLE_DEVICES=3 python3 tests/gain_lme_bench.py --test-only > "$ARTIFACTS/lme-gpu.jsonl"
    python3 -m shifted_attention.acer_qualification --normalization-mode slot_channel_time --device cuda --output "$ARTIFACTS/kernel-gpu.json"
    "${world[@]}" shifted_attention.acer_head_admission "${arch[@]}" --output "$ARTIFACTS/heads"
    "${world[@]}" shifted_attention.acer_ddp_qualification "${arch[@]}" --output "$ARTIFACTS/ddp.json"
    "${world[@]}" launch_trace.geometry --dataset "$CORPUS" --policy "$ARTIFACTS/geometry.json" "${arch[@]}"
    python3 -m launch_trace.production probe "${production[@]}" --output "$ARTIFACTS/probe" --warmup 8 --updates 96
    "${world[@]}" launch_trace.validation_timing --raw-cache "$RAW_CACHE" --dataset "$CORPUS" --policy "$ARTIFACTS/geometry.json" --output "$ARTIFACTS/validation-timing.json"
}

run_training() {
    timeout --signal=TERM --kill-after=60s 172730s python3 -m launch_trace.production "$1" "${production[@]}" --output "$ARTIFACTS/checkpoints/seed-17" --receipt "$ARTIFACTS/probe/throughput.json"
}

case "${1:-}" in
  qualify) qualify ;;
  train|resume) run_training "$1" ;;
  qualify-and-train) qualify; run_training train ;;
  *) echo 'Use qualify, train, resume, or qualify-and-train'; exit 2 ;;
esac
