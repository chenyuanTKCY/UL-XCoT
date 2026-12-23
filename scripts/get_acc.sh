#!/bin/bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
exec "${PYTHON_BIN:-python}" eval_answer.py \
  --data_path "${DATA_PATH:-${OUTPUT_PATH:-./outputs/polymath/ours}}" \
  "$@"
