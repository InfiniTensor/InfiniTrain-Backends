#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <build-dir> <gpt2-llmc-file> <llama3-llmc-file> <data-dir>" >&2
  exit 2
fi

BUILD_DIR="$(realpath "$1")"
GPT2_WEIGHTS="$(realpath "$2")"
LLAMA3_WEIGHTS="$(realpath "$3")"
DATA_DIR="$(realpath -m "$4")"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

for executable in gpt2 llama3; do
  if [[ ! -x "${BUILD_DIR}/${executable}" ]]; then
    echo "Missing ${BUILD_DIR}/${executable}; build dcu_${executable} first." >&2
    exit 1
  fi
done
for weights in "${GPT2_WEIGHTS}" "${LLAMA3_WEIGHTS}"; do
  if [[ ! -s "${weights}" ]]; then
    echo "Missing or empty checkpoint: ${weights}" >&2
    exit 1
  fi
done

python3 "${SCRIPT_DIR}/make_transformer_example_data.py" --output-dir "${DATA_DIR}"
export GLOG_logtostderr=1

run_example() {
  local name="$1"
  shift
  local log="${DATA_DIR}/${name}-pretrained.log"
  if "$@" >"${log}" 2>&1; then
    python3 "${SCRIPT_DIR}/check_training_loss.py" "${log}" --steps 1
    echo "${name}: PASS"
    tail -n 12 "${log}"
  else
    local status=$?
    echo "${name}: FAIL (exit ${status}); log: ${log}" >&2
    cat "${log}" >&2
    return "${status}"
  fi
}

run_example gpt2 "${BUILD_DIR}/gpt2" \
  --device=dcu --llmc_filepath="${GPT2_WEIGHTS}" \
  --input_bin="${DATA_DIR}/gpt2-smoke.bin" \
  --batch_size=1 --sequence_length=8 --total_batch_size=8 \
  --num_iteration=1 --freq_generate_txt=100000 --dtype=float32

run_example llama3 "${BUILD_DIR}/llama3" \
  --device=dcu --llmc_filepath="${LLAMA3_WEIGHTS}" \
  --input_bin="${DATA_DIR}/llama3-mixtral-smoke.bin" \
  --batch_size=1 --sequence_length=8 --total_batch_size=8 \
  --num_iteration=1 --freq_generate_txt=100000 --dtype=float32
