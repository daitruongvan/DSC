#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
SEEDS="${SEEDS:-2026 2027 2028 2029 2030 2031 2032 2033 2034 2035}"
METHODS="${METHODS:-ste dsh}"

# shellcheck disable=SC2086
python "$ROOT/run_experiment.py" \
  --surrogates $METHODS --seeds $SEEDS --restart-incomplete \
  --lr 0.0004 --lr-scheduler cosine --min-lr 0 \
  --num-workers "${WORKERS:-4}" \
  --data-root "${DATA_ROOT:-/workspace/data}" \
  --out-dir "${OUT_DIR:-$ROOT/outputs/review_protocol_cosine}"
