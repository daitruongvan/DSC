#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV="${VENV:-$ROOT/.venv}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"

"$PYTHON_BIN" -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --index-url "$TORCH_INDEX_URL" torch==2.9.1 torchvision==0.24.1
python -m pip install -r "$ROOT/requirements.txt"

for group in primary extensions; do
  for repo in dsh-mlp-mnist dsh-lenet-mnist dsh-resnet18-cifar10; do
    ln -sfn "$VENV" "$ROOT/$group/$repo/.venv"
  done
done

python "$ROOT/primary/dsh-mlp-mnist/scripts/check_env.py"
echo "Environment ready: $VENV"
