#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <build-dir> <data-dir>" >&2
  exit 2
fi

BUILD_DIR="$(realpath "$1")"
DATA_DIR="$(realpath -m "$2")"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

for executable in gpt2 llama3 mixtral; do
  if [[ ! -x "${BUILD_DIR}/${executable}" ]]; then
    echo "Missing ${BUILD_DIR}/${executable}; build dcu_${executable} first." >&2
    exit 1
  fi
done

python3 "${SCRIPT_DIR}/make_transformer_example_data.py" --output-dir "${DATA_DIR}"
export GLOG_logtostderr=1

run_example() {
  local name="$1" steps="$2"
  shift 2
  local log="${DATA_DIR}/${name}.log"
  if "$@" --num_iteration="${steps}" >"${log}" 2>&1; then
    python3 "${SCRIPT_DIR}/check_training_loss.py" "${log}" --steps "${steps}"
    echo "${name}: PASS"
    tail -n 12 "${log}"
  else
    local status=$?
    echo "${name}: FAIL (exit ${status}); log: ${log}" >&2
    cat "${log}" >&2
    return "${status}"
  fi
}

run_example gpt2 1 "${BUILD_DIR}/gpt2" \
  --device=dcu --model=d12 --input_bin="${DATA_DIR}/gpt2-smoke.bin" \
  --batch_size=1 --sequence_length=8 --total_batch_size=8 \
  --freq_generate_txt=100000 --dtype=float32

run_example llama3 1 "${BUILD_DIR}/llama3" \
  --device=dcu --input_bin="${DATA_DIR}/llama3-mixtral-smoke.bin" \
  --batch_size=1 --sequence_length=8 --total_batch_size=8 \
  --freq_generate_txt=100000 --dtype=float32

run_example mixtral 3 "${BUILD_DIR}/mixtral" \
  --device=dcu --input_bin="${DATA_DIR}/llama3-mixtral-smoke.bin" \
  --micro_batch_size=1 --sequence_length=8 --global_batch_size=1 \
  --dtype=float32
