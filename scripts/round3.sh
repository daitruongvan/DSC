#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
model="${MODEL:-mlp}"
job="${1:?Expected fixed, linear or queue}"
shift

case "$model" in
    mlp) workers=2 ;;
    lenet) workers=4 ;;
    *) echo "MODEL must be mlp or lenet" >&2; exit 2 ;;
esac
if [[ "${WORKERS:-$workers}" != "$workers" ]]; then
    echo "Use WORKERS=$workers for $model" >&2
    exit 2
fi
if [[ -n "${ALPHAS:-}" || -n "${SEEDS:-}" ]]; then
    if [[ "$job" == fixed && "$model" == mlp && "${ALPHAS:-}" == 1.0 && "${SEEDS:-}" == 2026 ]]; then
        job=identity
    else
        echo "Unset ALPHAS and SEEDS except for the MLP identity check (1.0, 2026)." >&2
        exit 2
    fi
fi
case "$job" in
    fixed|identity|linear) jobs=("$job") ;;
    queue) jobs=(fixed linear) ;;
    *) echo "Unknown job: $job" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
python_bin="${PYTHON_BIN:-$root/.venv/bin/python}"
if [[ -z "${PYTHON_BIN:-}" && ! -x "$python_bin" ]]; then
    python_bin=python3
fi
for task in "${jobs[@]}"; do
    "$python_bin" -u "$root/controls/run.py" --data-root "${DATA_ROOT:-/workspace/data}" \
        "$@" --model "$model" --job "$task"
done
