#!/usr/bin/env bash
set -euo pipefail

DCU_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKENDS_ROOT="${BACKENDS_ROOT:-$(cd "${DCU_SCRIPT_DIR}/../../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-${BACKENDS_ROOT}/build-dcu}"
OUT_DIR="${OUT_DIR:-${BUILD_DIR}/fm9gv_benchmark_results}"
GPU_ID="${GPU_ID:-0}"
NUM_GPUS="${NUM_GPUS:-1}"
DCU_LAUNCH_MODE="${DCU_LAUNCH_MODE:-thread}"
DTYPE="${DTYPE:-bfloat16}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
STEPS="${STEPS:-20}"
WARMUP_STEPS="${WARMUP_STEPS:-2}"
BUILD_JOBS="${BUILD_JOBS:-16}"
PYTHON="${PYTHON:-python3}"
LOSS_ATOL="${LOSS_ATOL:-0.05}"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
case "${1:-}" in
  --invalidate-training-reports)
    rm -f -- "${OUT_DIR}/comparison.json" "${OUT_DIR}/comparison.log" ;;
  --invalidate-strict-report)
    rm -f -- "${OUT_DIR}/strict-gradient-comparison.json" ;;
esac
if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_GPUS must be a positive integer" >&2; exit 2
fi
if [[ "${DTYPE}" != bfloat16 && "${DTYPE}" != float32 ]]; then
  echo "DTYPE must be bfloat16 or float32" >&2; exit 2
fi
if [[ "${DCU_LAUNCH_MODE}" != thread && "${DCU_LAUNCH_MODE}" != process ]]; then
  echo "DCU_LAUNCH_MODE must be thread or process" >&2; exit 2
fi
if [[ -n "${DCU_VISIBLE_DEVICES:-${GPU_IDS:-}}" ]]; then
  export HIP_VISIBLE_DEVICES="${DCU_VISIBLE_DEVICES:-${GPU_IDS}}"
else
  HIP_VISIBLE_DEVICES="${GPU_ID}"
  for ((index=1; index<NUM_GPUS; ++index)); do
    HIP_VISIBLE_DEVICES+=",$((GPU_ID + index))"
  done
  export HIP_VISIBLE_DEVICES
fi
SAMPLE_BIN="${OUT_DIR}/pytorch_sample.bin"
VPM_INPUT_BIN="${OUT_DIR}/vpm_input_${DTYPE/bfloat16/bf16}.bin"
if [[ "${NUM_GPUS}" -gt 1 ]]; then
  SAMPLE_BIN="${OUT_DIR}/pytorch_sample.rank{rank}.bin"
  VPM_INPUT_BIN="${OUT_DIR}/vpm_input_${DTYPE/bfloat16/bf16}.rank{rank}.bin"
fi

require_model() {
  : "${MODEL_DIR:?Set MODEL_DIR to the official FM9G4B-V model directory}"
  test -f "${MODEL_DIR}/config.json" || {
    echo "Missing ${MODEL_DIR}/config.json" >&2; exit 2;
  }
}
