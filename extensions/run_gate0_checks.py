#!/usr/bin/env python3
"""Run no-training Gate-0 checks and optionally audit all completed outputs."""

from __future__ import annotations

import argparse
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPOSITORIES = ("dsh-mlp-mnist", "dsh-lenet-mnist", "dsh-resnet18-cifar10")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=None,
        help="Optional directory containing one output folder per repository.",
    )
    parser.add_argument("--skip-output-audit", action="store_true")
    args = parser.parse_args()

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    failures = 0 if result.wasSuccessful() else 1

    outputs_root = args.outputs_root or (ROOT / "outputs")
    audit_outputs = not args.skip_output_audit and outputs_root.exists()
    if not args.skip_output_audit and not outputs_root.exists():
        print(f"\nINFO: no outputs directory at {outputs_root}; unit/static checks only.")
        print("Pass --outputs-root PATH to audit existing run artifacts.")
    if audit_outputs:
        for repo in REPOSITORIES:
            experiment_dir = outputs_root / repo
            if not experiment_dir.exists():
                print(f"FAIL: output directory not found: {experiment_dir}")
                failures += 1
                continue
            command = [
                sys.executable,
                str(ROOT / "validate_protocol_outputs.py"),
                "--experiment-dir",
                str(experiment_dir),
            ]
            print(f"\n=== Existing-output audit: {repo} ===")
            completed = subprocess.run(command, cwd=ROOT)
            failures += completed.returncode != 0

    if failures:
        print("\nGATE 0: FAILED")
        return 1
    print("\nGATE 0: PASSED (no training was executed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
