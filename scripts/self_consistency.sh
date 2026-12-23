#!/bin/bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="${VLLM_SRC:-$PWD/hidden_vllm}${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${DEVICE_ID:-}" ]]; then export CUDA_VISIBLE_DEVICES="$DEVICE_ID"; fi
if [[ -n "${MODEL_PATH:-}" ]]; then export ULXCOT_MODEL_PATH="$MODEL_PATH"; fi
exec "${PYTHON_BIN:-python}" process_query.py \
  --test_mode self_consistency_acc \
  --dataset polymath \
  --output_path "${OUTPUT_PATH:-./outputs/polymath/self_consistency_acc}/" \
  "$@"
