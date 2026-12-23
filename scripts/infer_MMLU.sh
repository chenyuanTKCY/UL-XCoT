#!/bin/bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="${VLLM_SRC:-$PWD/hidden_vllm}${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${DEVICE_ID:-}" ]]; then export CUDA_VISIBLE_DEVICES="$DEVICE_ID"; fi
if [[ -n "${MODEL_PATH:-}" ]]; then export ULXCOT_MODEL_PATH="$MODEL_PATH"; fi
routing="${LOGIC_RESULT_PATH:-./dataset/MMLU-ProX-Lite_2col_tsv_by_lang/routing_results.json}"
if [[ ! -s "$routing" ]]; then
  route_args=()
  args=("$@")
  for i in "${!args[@]}"; do
    case "${args[i]}" in
      --svd_stages) route_args+=(--svd_stages "${args[i+1]:?Missing svd_stages}") ;;
      --svd_stages=*) route_args+=("${args[i]}") ;;
    esac
  done
  bash scripts/get_assislan.sh --dataset MMLU --logic_result_path "$routing" "${route_args[@]}"
fi
exec "${PYTHON_BIN:-python}" process_query.py \
  --test_mode CLSP_cost \
  --dataset MMLU \
  --query_diff single \
  --output_path "${OUTPUT_PATH:-./outputs/MMLU/CLSP_cost}/" \
  --logic_result_path "$routing" \
  "$@"
