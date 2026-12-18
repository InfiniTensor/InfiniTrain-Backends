#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <build-dir> <llama3-llmc-file> <input-bin> <log-file>" >&2
  exit 2
fi

BUILD_DIR="$(realpath "$1")"
WEIGHTS="$(realpath "$2")"
INPUT_BIN="$(realpath "$3")"
LOG_FILE="$(realpath -m "$4")"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

[[ -x "${BUILD_DIR}/llama3" ]] || {
  echo "Missing executable: ${BUILD_DIR}/llama3" >&2
  exit 1
}
[[ -s "${WEIGHTS}" ]] || {
  echo "Missing or empty checkpoint: ${WEIGHTS}" >&2
  exit 1
}
[[ -s "${INPUT_BIN}" ]] || {
  echo "Missing or empty input: ${INPUT_BIN}" >&2
  exit 1
}

mkdir -p "$(dirname -- "${LOG_FILE}")"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export GLOG_logtostderr=1

torchrun --standalone --nnodes=1 --nproc_per_node=2 --no_python \
  "${BUILD_DIR}/llama3" \
  --device=dcu --tensor_parallel=2 --llmc_filepath="${WEIGHTS}" \
  --input_bin="${INPUT_BIN}" --batch_size=1 --sequence_length=8 \
  --total_batch_size=8 --num_iteration=1 --freq_generate_txt=100000 \
  --dtype=float32 >"${LOG_FILE}" 2>&1

python3 "${SCRIPT_DIR}/check_training_loss.py" "${LOG_FILE}" --steps 1
echo "LLaMA 3 TP=2 one-step training passed. Log: ${LOG_FILE}"
grep -E "Model Config:|n_layer|n_embd|n_kv_head|step +1/1|Model loaded to device" \
  "${LOG_FILE}" | tail -n 16
