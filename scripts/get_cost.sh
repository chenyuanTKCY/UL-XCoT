#!/bin/bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON_BIN:-python}" get_cost.py \
  --path "${PATH_TO_RESULTS:-${OUTPUT_PATH:-./outputs/polymath/ours}}/" \
  "$@"
