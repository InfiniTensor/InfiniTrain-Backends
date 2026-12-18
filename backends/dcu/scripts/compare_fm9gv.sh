#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fm9gv_common.sh"
"${PYTHON}" "${DCU_SCRIPT_DIR}/fm9gv/compare_fm9gv_training.py" \
  --infinitrain-json="${OUT_DIR}/infinitrain_metrics.json" \
  --pytorch-json="${OUT_DIR}/pytorch_metrics.json" \
  --infinitrain-initial="${OUT_DIR}/infinitrain_patch_initial.bin" \
  --pytorch-initial="${OUT_DIR}/pytorch_patch_initial.bin" \
  --infinitrain-final="${OUT_DIR}/infinitrain_patch_after_final.bin" \
  --pytorch-final="${OUT_DIR}/pytorch_patch_after_final.bin" \
  --infinitrain-grad="${OUT_DIR}/infinitrain_patch_grad_final.bin" \
  --pytorch-grad="${OUT_DIR}/pytorch_patch_grad_final.bin" \
  --require-update --expected-world-size="${NUM_GPUS}" --sample-bin="${SAMPLE_BIN}" \
  --expected-steps="${STEPS}" --loss-atol="${LOSS_ATOL}" \
  --output-json="${OUT_DIR}/comparison.json" | tee "${OUT_DIR}/comparison.log"
