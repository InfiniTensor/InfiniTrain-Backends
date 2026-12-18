#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/fm9gv_common.sh" --invalidate-training-reports
bash "${SCRIPT_DIR}/run_pytorch_fm9gv.sh"
bash "${SCRIPT_DIR}/run_infinitrain_fm9gv.sh"
bash "${SCRIPT_DIR}/compare_fm9gv.sh"
