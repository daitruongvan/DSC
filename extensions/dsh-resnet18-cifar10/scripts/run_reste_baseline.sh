#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
SEEDS="${SEEDS:-2026 2027 2028 2029 2030 2031 2032 2033 2034 2035}"

# shellcheck disable=SC2086
python "$ROOT/run_experiment.py" --surrogates reste --seeds $SEEDS --restart-incomplete \
  --reste-o-end "${RESTE_O_END:-3}" \
  --reste-threshold "${RESTE_THRESHOLD:-1.5}" \
  --reste-interval "${RESTE_INTERVAL:-0.1}" \
  --num-workers "${WORKERS:-8}" \
  --data-root "${DATA_ROOT:-/workspace/data}" \
  --out-dir "${OUT_DIR:-$ROOT/outputs/review_protocol}"
