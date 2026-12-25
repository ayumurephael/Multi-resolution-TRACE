#!/usr/bin/env bash
# Start only from the GitHub-verified, detached, clean tree. One local six-card worker group.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VERIFIED_SHA:?Export the verified published commit}"
export ROOT="${ROOT:-/home/zhangchen/2026-12-24/mr-trace}"
export OLD="${OLD:-/data1/zhangchen/2026-12-04/release-2016k-data-generator}"
export CACHE="${CACHE:-/data1/zhangchen/2026-12-24/joint}"
export GEN="${GEN:-/home/zhangchen/2026-12-04/data-generator-2016k/versions/3b31e5a33301e04f8606b601302814d08711d55e}"
export OUT="${OUT:-$ROOT/runs/$VERIFIED_SHA}"
if [[ -f /home/zhangchen/2026-11-26/research-platform/env.sh ]]; then
  source /home/zhangchen/2026-11-26/research-platform/env.sh
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$ROOT/numba"
export SSTER_DATA_SRC="$GEN"
export PYTHONPATH="$GEN:/data1/zhangchen/2026-11-26/vendor"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 CUDA_DEVICE_ORDER=PCI_BUS_ID NVIDIA_TF32_OVERRIDE=0
export PYTORCH_ALLOC_CONF=expandable_segments:True MRTRACE_ROUTE_REFERENCE=0
export MRTRACE_FINISH_STEPS="${MRTRACE_FINISH_STEPS:-0}"
[[ "$MRTRACE_FINISH_STEPS" =~ ^[01]$ ]] || exit 33
test "$(git rev-parse HEAD)" = "$VERIFIED_SHA" && test -z "$(git status --porcelain)" || exit 31
mkdir -p "$OUT"
exec 9>"$ROOT/job.lock"
flock -n 9 || { echo "An existing job holds the launch lock"; exit 32; }
mode="${1:-auto}"
if [[ "$mode" == train && "${MRTRACE_FAST48:-0}" == 1 ]]; then
    export MRTRACE_FINISH_STEPS=0
    export CUDA_VISIBLE_DEVICES="${MRTRACE_RESTORE_ORDER:?restore the admitted GPU order}"
    python3 -c 'import os; assert sorted(os.environ["CUDA_VISIBLE_DEVICES"].split(","))==list("012345")'
fi
if [[ "$mode" == fast48 ]]; then
    export MRTRACE_FINISH_STEPS=0 MRTRACE_FAST48=1
    exec python3 -m launch_joint.auto48
fi
base=(torchrun --standalone --nnodes=1 --nproc_per_node=6 -m)
inputs=(--release "$OLD" --cache "$CACHE" --output "$OUT")
check() {
    python3 -m pytest -p no:cacheprovider -q --tb=short tests/test_joint_*.py tests/test_occupancy.py tests/test_acer_slot.py
    "${base[@]}" shifted_attention.joint_verify "$OUT"
}
phase() {
    local cmd=()
    if [[ "$1" = train && "$MRTRACE_FINISH_STEPS" = 0 ]]; then
        cmd=(timeout --kill-after=30s 172770s)
    fi
    "${cmd[@]}" "${base[@]}" shifted_attention.joint_train "$1" "${inputs[@]}" "${@:2}"
}
wait_for() {
    until test -f "$1"; do
        echo "$(date -u +%FT%TZ) waiting for sealed manifest $1"
        sleep 120
    done
}
ready() {
    nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader,nounits |
        awk -F, -v floor="$1" 'NR<=6 {if ($2 !~ /H100/ || $3+0 < floor) bad=1} END {exit (NR!=6 || bad)}'
}
wait_memory() {
    until ready "$1"; do
        echo "$(date -u +%FT%TZ) waiting for 6 H100, minimum free MiB at dispatch $1"
        nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader
        sleep 120
    done
}
wait_placement() {
    until python3 launch_joint/capacity.py "$OUT"; do
        echo "$(date -u +%FT%TZ) waiting for an admissible six-H100 placement"
        nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader
        sleep 60
    done
}
case "$mode" in
    verify) check ;;
    probe) shift; "${base[@]}" shifted_attention.joint_probe "$OLD" "$CACHE" "$OUT/diagnostic" "$@" ;;
    pilot|qualify|train) shift; phase "$mode" "$@" ;;
    auto)
        # _PILOT is insufficient to qualify or start production.
        wait_for "$CACHE/plans/train/_PILOT"
        if [[ ! -f "$OUT/equivalence.json" ]]; then
            wait_memory 12288
            check
        fi
        if [[ ! -f "$OUT/timing.json" ]]; then
            # Only ranks with full-window capacity may run the largest main views.
            wait_placement
            phase pilot
            test -s "$OUT/timing.json" || { echo 'NOT ADMITTED: throughput'; exit 42; }
        fi
        wait_for "$CACHE/plans/train/_SUCCESS"
        wait_for "$CACHE/plans/validation/_SUCCESS"
        wait_placement
        phase qualify
        python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 43)' "$OUT/admission.json"
        wait_placement
        phase train
        ;;
    *) echo "Expected fast48, auto, verify, probe, pilot, qualify, or train"; exit 2 ;;
esac
