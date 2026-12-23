#!/bin/bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${MODEL_PATH:-}" ]]; then export ULXCOT_MODEL_PATH="$MODEL_PATH"; fi
exec "${PYTHON_BIN:-python}" get_assistant_languages.py \
  --get_similar_languages_mode single \
  "$@"
