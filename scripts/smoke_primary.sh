#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
export DATA_ROOT="${DATA_ROOT:-/workspace/data}"
export GPU_ID="${GPU_ID:-0}"

for repo in dsh-mlp-mnist dsh-lenet-mnist dsh-resnet18-cifar10; do
  echo "== $repo =="
  (
    cd "$ROOT/primary/$repo"
    VENV="$ROOT/.venv" bash scripts/smoke_test.sh
  )
done
