#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python "$ROOT/scripts/check_env.py"
python "$ROOT/run_experiment.py" \
  --smoke --surrogates ste dsh --seeds 9002 --overwrite \
  --lr 0.0004 --lr-scheduler cosine --min-lr 0 \
  --num-workers "${WORKERS:-4}" \
  --data-root "${DATA_ROOT:-/workspace/data}" \
  --out-dir "$ROOT/outputs/smoke_standard_lr"
echo "Standard-LR LeNet smoke test completed; output is protocol-invalid by design."
