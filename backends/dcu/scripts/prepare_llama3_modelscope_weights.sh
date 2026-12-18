#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <model-dir> <output-llmc-file>" >&2
  exit 2
fi

MODEL_ID="${LLAMA3_MODELSCOPE_ID:-LLM-Research/Meta-Llama-3-8B-Instruct}"
MODEL_DIR="$(realpath -m "$1")"
OUTPUT_FILE="$(realpath -m "$2")"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

command -v modelscope >/dev/null || {
  echo "ModelScope CLI is required; install it in the pinned environment." >&2
  exit 1
}
mkdir -p "$MODEL_DIR" "$(dirname -- "$OUTPUT_FILE")"
modelscope download --model "$MODEL_ID" --local_dir "$MODEL_DIR" \
  --include config.json model.safetensors.index.json '*.safetensors'
python3 "$SCRIPT_DIR/convert_llama3_hf_to_infinitrain.py" \
  --model-dir "$MODEL_DIR" --output "$OUTPUT_FILE"
