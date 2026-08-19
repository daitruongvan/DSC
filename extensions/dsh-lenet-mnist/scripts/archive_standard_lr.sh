#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/review_protocol_cosine}"
TAG="${TAG:-$(hostname)}"
ARCHIVE="${ARCHIVE:-$ROOT/lenet_standard_lr_results_${TAG}.tar.gz}"
test -d "$OUT_DIR"
tar -C "$(dirname "$OUT_DIR")" -czf "$ARCHIVE" "$(basename "$OUT_DIR")"
sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
echo "$ARCHIVE"
echo "$ARCHIVE.sha256"
