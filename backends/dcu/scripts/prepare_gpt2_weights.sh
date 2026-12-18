#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <asset-dir> <output-llmc-file>" >&2
  exit 2
fi

ASSET_DIR="$(realpath -m "$1")"
OUTPUT_FILE="$(realpath -m "$2")"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="https://openaipublic.blob.core.windows.net/gpt-2/models/124M"

mkdir -p "${ASSET_DIR}" "$(dirname -- "${OUTPUT_FILE}")"
mkdir -p "${ASSET_DIR}/pytorch"
for file in checkpoint hparams.json model.ckpt.index model.ckpt.meta \
  model.ckpt.data-00000-of-00001; do
  curl -fL --retry 3 -C - -o "${ASSET_DIR}/${file}" "${BASE_URL}/${file}"
done

if [[ -n "${TF_SITE_PACKAGES:-}" ]]; then
  export PYTHONPATH="${TF_SITE_PACKAGES}:${PYTHONPATH:-}"
fi
export TF_CPP_MIN_LOG_LEVEL=2

python3 -m transformers.models.gpt2.convert_gpt2_original_tf_checkpoint_to_pytorch \
  --gpt2_checkpoint_path="${ASSET_DIR}/model.ckpt" \
  --pytorch_dump_folder_path="${ASSET_DIR}/pytorch"
python3 "${SCRIPT_DIR}/convert_gpt2_hf_to_infinitrain.py" \
  --model-dir "${ASSET_DIR}/pytorch" --output "${OUTPUT_FILE}"
