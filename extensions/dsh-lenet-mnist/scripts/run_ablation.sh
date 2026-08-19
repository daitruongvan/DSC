#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
SEEDS="${SEEDS:-2026 2027 2028 2029 2030}"
VARIANTS="${VARIANTS:-flip_only grad_only additive_score no_ema no_reference ema_reference fixed_alpha}"

# Intentional word splitting for seed and variant lists.
# shellcheck disable=SC2086
python "$ROOT/run_ablation.py" \
  --seeds $SEEDS --variants $VARIANTS --restart-incomplete \
  --num-workers "${WORKERS:-4}" \
  --data-root "${DATA_ROOT:-/workspace/data}" \
  --out-dir "${OUT_DIR:-$ROOT/outputs/review_protocol_ablation}"
