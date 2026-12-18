#!/usr/bin/env bash
set -euo pipefail
export NUM_GPUS="${NUM_GPUS:-2}"
export DTYPE=float32
export STEPS=1
export WARMUP_STEPS=0
export LEARNING_RATE=0
source "$(dirname "${BASH_SOURCE[0]}")/fm9gv_common.sh" --invalidate-strict-report
export GRADIENT_SNAPSHOT_DIR="${OUT_DIR}/strict-gradient-snapshots"
bash "${DCU_SCRIPT_DIR}/run_pytorch_fm9gv.sh"
bash "${DCU_SCRIPT_DIR}/run_infinitrain_fm9gv.sh"
"${PYTHON}" "${DCU_SCRIPT_DIR}/fm9gv/compare_strict_gradients.py" \
  --expected-world-size="$NUM_GPUS" \
  --actual "${GRADIENT_SNAPSHOT_DIR}/infinitrain" \
  --reference "${GRADIENT_SNAPSHOT_DIR}/pytorch" \
  --output-json "${OUT_DIR}/strict-gradient-comparison.json"
