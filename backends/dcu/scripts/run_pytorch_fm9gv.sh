#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fm9gv_common.sh"
require_model
: "${FINETUNE_DIR:?Set FINETUNE_DIR to the official FM9G4B-V/finetune directory}"
DATA_JSON="${DATA_JSON:-${FINETUNE_DIR}/data.json}"
launcher=("${PYTHON}")
if [[ "${NUM_GPUS}" -gt 1 ]]; then
  launcher+=(-m torch.distributed.run --standalone --nproc_per_node="${NUM_GPUS}")
fi
snapshot_options=()
if [[ -n "${GRADIENT_SNAPSHOT_DIR:-}" ]]; then
  snapshot_options+=(--gradient-snapshot-dir "${GRADIENT_SNAPSHOT_DIR}/pytorch")
fi

"${launcher[@]}" "${DCU_SCRIPT_DIR}/fm9gv/prepare_fm9gv_multimodal_alignment.py" \
  --model-dir "${MODEL_DIR}" \
  --finetune-dir "${FINETUNE_DIR}" \
  --data-json "${DATA_JSON}" \
  --output-bin "${SAMPLE_BIN}" \
  --vpm-input-bin "${VPM_INPUT_BIN}" \
  --reference-grad-bin "${OUT_DIR}/pytorch_vision_grad.bin" \
  --reference-json "${OUT_DIR}/pytorch_metrics.json" \
  --dtype "${DTYPE}" --attention eager --max-slice-nums 1 \
  --iterations "${STEPS}" --warmup-iterations "${WARMUP_STEPS}" \
  --learning-rate "${LEARNING_RATE}" --adam-beta2 0.95 --weight-decay 0.1 \
  --max-grad-norm 1.0 --fp32-master-weights --tune-vision --no-tune-llm --seed 0 \
  --parameter-initial-output-name vpm.embeddings.patch_embedding.weight \
  --parameter-initial-output-bin "${OUT_DIR}/pytorch_patch_initial.bin" \
  --parameter-grad-name vpm.embeddings.patch_embedding.weight \
  --parameter-grad-bin "${OUT_DIR}/pytorch_patch_grad_final.bin" \
  --parameter-output-name vpm.embeddings.patch_embedding.weight \
  --parameter-output-bin "${OUT_DIR}/pytorch_patch_after_final.bin" \
  "${snapshot_options[@]}" \
  2>&1 | tee "${OUT_DIR}/pytorch.log"
