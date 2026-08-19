#!/usr/bin/env python3
"""Read-only status for the reduced LeNet ablation package."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "outputs" / "review_protocol_ablation"
VARIANTS = ["flip_only", "grad_only", "additive_score", "no_ema", "no_reference", "ema_reference", "fixed_alpha"]
SEEDS = list(range(2026, 2031))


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
variants = config.get("variants", VARIANTS)
seeds = [int(seed) for seed in config.get("seeds", SEEDS)]
epochs = int(config.get("epochs", 500))
print(f"repo={ROOT.name} output={OUT} epochs={epochs}")
total = 0
for variant in variants:
    complete = []
    incomplete = []
    for seed in seeds:
        run = OUT / variant / f"seed_{seed}"
        epoch = last_epoch(run / "epoch_metrics.jsonl")
        test = read_json(run / "test_metrics.json")
        manifest = read_json(run / "run_manifest.json")
        ok = (
            epoch == epochs
            and (run / "best_by_validation.pt").is_file()
            and test.get("protocol_valid") is True
            and test.get("test_evaluations") == 1
            and test.get("dsh_variant") == variant
            and manifest.get("args", {}).get("dsh_variant") == variant
        )
        if ok:
            complete.append(seed)
        elif run.exists():
            incomplete.append(f"{seed}(e{epoch})")
    total += len(complete)
    print(f"{variant:<16} {len(complete)}/{len(seeds)} complete={complete or '-'} incomplete={','.join(incomplete) or '-'}")
print(f"TOTAL {total}/{len(variants) * len(seeds)} runs complete")
