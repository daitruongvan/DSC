#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="${1:-$ROOT/result_archives/results_$STAMP.tar.gz}"

mkdir -p "$(dirname "$DEST")"
if [[ ! -d "$ROOT/outputs" ]]; then
  echo "No outputs directory found." >&2
  exit 1
fi

tar --exclude='*.pt' --exclude='*.pth' -czf "$DEST" -C "$ROOT" outputs experiment_manifest.json
echo "Created $DEST"
