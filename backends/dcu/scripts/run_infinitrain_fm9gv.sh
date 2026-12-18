#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/fm9gv_common.sh"
require_model
MODEL_DIR="$(cd "${MODEL_DIR}" && pwd)"
for checkpoint in fm9gv_text_fp32.bin fm9gv_vision_fp32.bin fm9gv_resampler_fp32.bin; do
  test -f "${MODEL_DIR}/${checkpoint}" || {
    echo "Missing ${MODEL_DIR}/${checkpoint}; see backends/dcu/README.md." >&2; exit 2;
  }
done
for ((rank=0; rank<NUM_GPUS; ++rank)); do
  for template in "${SAMPLE_BIN}" "${VPM_INPUT_BIN}"; do
    sample="${template/\{rank\}/${rank}}"
    test -f "${sample}" || {
      echo "Missing ${sample}; run run_pytorch_fm9gv.sh first." >&2; exit 2;
    }
  done
done
cmake --build "${BUILD_DIR}" --target dcu_fm9gv_multimodal_alignment -j "${BUILD_JOBS}"
export GLOG_logtostderr=1
snapshot_options=()
if [[ -n "${GRADIENT_SNAPSHOT_DIR:-}" ]]; then
  mkdir -p "${GRADIENT_SNAPSHOT_DIR}"
  snapshot_root="$(cd "${GRADIENT_SNAPSHOT_DIR}" && pwd)"
  snapshot_options+=(--gradient_snapshot_dir="${snapshot_root}/infinitrain")
fi
autocast=true
if [[ "${DTYPE}" == float32 ]]; then autocast=false; fi
binary="$(cd "${BUILD_DIR}" && pwd)/fm9gv_multimodal_alignment"
launcher=()
binary_gpus="${NUM_GPUS}"
if [[ "${DCU_LAUNCH_MODE}" == process ]]; then
  launcher=("${PYTHON}" -m torch.distributed.run --standalone --no-python --nproc_per_node="${NUM_GPUS}")
  binary_gpus=1
fi
export INFINI_RUN_ID="${INFINI_RUN_ID:-fm9gv-$(date +%s%N)-$$-${RANDOM}}"
if ! [[ "${INFINI_RUN_ID}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "INFINI_RUN_ID must contain only letters, digits, dot, underscore or hyphen" >&2; exit 2
fi
cd "${OUT_DIR}"
"${launcher[@]}" "${binary}" \
  --fm9gv_filepath="${MODEL_DIR}/fm9gv_text_fp32.bin" \
  --sample_bin="${SAMPLE_BIN}" \
  --vision_filepath="${MODEL_DIR}/fm9gv_vision_fp32.bin" \
  --vpm_input_bin="${VPM_INPUT_BIN}" \
  --resampler_filepath="${MODEL_DIR}/fm9gv_resampler_fp32.bin" \
  --device=dcu --dtype="${DTYPE}" --autocast="${autocast}" --backward=true --num_gpus="${binary_gpus}" \
  --num_iterations="${STEPS}" --warmup_iterations="${WARMUP_STEPS}" \
  --learning_rate="${LEARNING_RATE}" --adam_beta2=0.95 --weight_decay=0.1 --max_grad_norm=1 \
  --fp32_master_weights=true --tune_vision=true --tune_llm=false \
  --metrics_json="${OUT_DIR}/infinitrain_metrics.json" \
  --parameter_initial_output_name=vpm.embeddings.patch_embedding.weight \
  --parameter_initial_output_bin="${OUT_DIR}/infinitrain_patch_initial.bin" \
  --parameter_grad_output_name=vpm.embeddings.patch_embedding.weight \
  --parameter_grad_output_bin="${OUT_DIR}/infinitrain_patch_grad_final.bin" \
  --parameter_output_name=vpm.embeddings.patch_embedding.weight \
  --parameter_output_bin="${OUT_DIR}/infinitrain_patch_after_final.bin" \
  "${snapshot_options[@]}" \
  2>&1 | tee "${OUT_DIR}/infinitrain.log"
