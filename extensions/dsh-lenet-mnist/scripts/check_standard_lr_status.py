#!/usr/bin/env python3
"""Read-only seed-level status for the standard-LR experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "outputs" / "review_protocol_cosine"
DEFAULT_SEEDS = list(range(2026, 2036))


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def last_epoch(path: Path) -> int:
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return int(json.loads(lines[-1]).get("epoch", 0)) if lines else 0
    except Exception:
        return 0


config = read_json(OUT / "experiment_config.json")
seeds = sorted(int(seed) for seed in config.get("seeds", DEFAULT_SEEDS))
epochs = int(config.get("epochs", 500))
print(f"repo={ROOT.name} output={OUT}")
print(f"expected: methods=ste,dsh seeds={seeds} epochs={epochs} scheduler=cosine")

total_complete = 0
for method in ("ste", "dsh"):
    complete: list[int] = []
    incomplete: list[str] = []
    for seed in seeds:
        run = OUT / method / f"seed_{seed}"
        epoch = last_epoch(run / "epoch_metrics.jsonl")
        test = read_json(run / "test_metrics.json")
        manifest = read_json(run / "run_manifest.json")
        ok = (
            epoch == epochs
            and (run / "best_by_validation.pt").is_file()
            and int(test.get("test_evaluations", 0)) == 1
            and bool(test.get("protocol_valid"))
            and manifest.get("args", {}).get("lr_scheduler") == "cosine"
        )
        if ok:
            complete.append(seed)
        elif run.exists():
            incomplete.append(f"{seed}(e{epoch})")
    total_complete += len(complete)
    print(f"{method.upper()} complete {len(complete)}/{len(seeds)}: {complete or '-'}")
    print(f"{method.upper()} incomplete: {', '.join(incomplete) if incomplete else '-'}")

print(f"TOTAL complete {total_complete}/{2 * len(seeds)} runs")
