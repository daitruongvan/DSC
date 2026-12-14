#!/usr/bin/env python3
"""Audit completed review-protocol runs before using them in the paper."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


REQUIRED_EPOCH_KEYS = {
    "epoch", "seed", "split_seed", "surrogate", "lr_used", "lr_next",
    "train", "validation", "layers",
}


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def contains_test_key(value):
    if isinstance(value, dict):
        return any(
            str(key).lower().startswith("test") or contains_test_key(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(contains_test_key(child) for child in value)
    return False


def audit_run(run_dir, include_invalid):
    errors = []
    required_files = [
        "run_manifest.json", "split_manifest.json", "epoch_metrics.jsonl",
        "best_by_validation.pt", "test_metrics.json",
    ]
    for name in required_files:
        if not (run_dir / name).is_file():
            errors.append(f"missing {name}")
    if errors:
        return None, errors

    manifest = load_json(run_dir / "run_manifest.json")
    split = load_json(run_dir / "split_manifest.json")
    test = load_json(run_dir / "test_metrics.json")
    run_args = manifest.get("args", {})
    if not include_invalid and manifest.get("protocol_valid") is not True:
        errors.append("protocol_valid is false (smoke/incomplete run)")
    if test.get("protocol_valid") is not manifest.get("protocol_valid"):
        errors.append("run/test protocol_valid flags disagree")
    if manifest.get("selection_metric") != "validation_accuracy":
        errors.append("checkpoint selection is not validation_accuracy")
    if manifest.get("test_policy") != "evaluate selected checkpoint once after training":
        errors.append("unexpected test policy in run manifest")
    if test.get("checkpoint_selected_by") != "validation_accuracy":
        errors.append("test checkpoint was not recorded as validation-selected")
    if test.get("test_evaluations") != 1:
        errors.append(f"test_evaluations={test.get('test_evaluations')}, expected 1")
    for key in ("seed", "split_seed", "surrogate"):
        if test.get(key) != run_args.get(key):
            errors.append(f"test {key} does not match run manifest")
    if split.get("split_seed") != run_args.get("split_seed"):
        errors.append("split seed does not match run manifest")
    if not isinstance(split.get("indices_sha256"), str) or not split["indices_sha256"]:
        errors.append("split identity is missing")
    if not isinstance(test.get("seed"), int) or not isinstance(test.get("surrogate"), str) or not test["surrogate"]:
        errors.append("missing or invalid seed or method")

    rows = []
    with (run_dir / "epoch_metrics.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"invalid JSON on epoch line {line_number}: {exc}")
                continue
            missing = REQUIRED_EPOCH_KEYS - set(row)
            if missing:
                errors.append(f"epoch line {line_number} missing {sorted(missing)}")
            if any(row.get(k) != run_args.get(k) for k in ("seed", "split_seed", "surrogate")):
                errors.append(f"epoch identity mismatch at line {line_number}")
            if contains_test_key(row):
                errors.append(f"test information leaked into epoch line {line_number}")
            rows.append(row)
    if not rows:
        errors.append("epoch_metrics.jsonl has no rows")
    else:
        expected_epochs = int(run_args.get("epochs", len(rows)))
        epochs = [int(row.get("epoch", -1)) for row in rows]
        if epochs != list(range(1, expected_epochs + 1)):
            errors.append(f"epoch sequence is incomplete or non-contiguous: {len(rows)}/{expected_epochs}")
        selected_epoch = test.get("selected_epoch")
        selected_rows = [row for row in rows if row.get("epoch") == selected_epoch]
        if len(selected_rows) != 1:
            errors.append("selected_epoch is not present exactly once in epoch metrics")
        else:
            selected_row = selected_rows[0]
            if selected_row.get("selected_as_best") is not True:
                errors.append("selected_epoch is not marked selected_as_best")
            if not math.isclose(float(selected_row["validation"]["accuracy"]),
                                float(test.get("selected_validation_accuracy", "nan")),
                                rel_tol=0, abs_tol=1e-9):
                errors.append("selected validation accuracy does not match epoch log")
            if not math.isclose(float(selected_row["validation"]["loss"]),
                                float(test.get("selected_validation_loss", "nan")),
                                rel_tol=0, abs_tol=1e-12):
                errors.append("selected validation loss does not match epoch log")
        max_accuracy = max(float(row["validation"]["accuracy"]) for row in rows)
        earliest_max_epoch = min(
            int(row["epoch"])
            for row in rows
            if float(row["validation"]["accuracy"]) == max_accuracy
        )
        if selected_epoch != earliest_max_epoch:
            errors.append("selected checkpoint is not the earliest maximum-validation-accuracy epoch")

        if test.get("surrogate") == "reste" and len(rows) == expected_epochs:
            try:
                order_end = float(run_args["reste_o_end"])
                threshold = float(run_args["reste_threshold"])
                interval = float(run_args["reste_interval"])
            except (KeyError, TypeError, ValueError):
                errors.append("ReSTE manifest is missing valid o_end/threshold/interval values")
            else:
                if order_end < 1.0 or not (0.0 < interval < threshold):
                    errors.append("invalid ReSTE hyperparameter ordering")
                expected_orders = []
                for epoch_index in range(expected_epochs):
                    ratio = epoch_index / expected_epochs
                    beta = 1.0 - math.cos(ratio * math.pi * 0.5)
                    expected_orders.append(1.0 + beta * (order_end - 1.0))
                recorded_orders = [row.get("reste_order") for row in rows]
                if any(value is None for value in recorded_orders):
                    errors.append("ReSTE epoch log is missing reste_order")
                elif any(
                    not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
                    for actual, expected in zip(recorded_orders, expected_orders)
                ):
                    errors.append("ReSTE order trajectory does not match the official cosine schedule")
                for line_number, row in enumerate(rows, 1):
                    for layer, metrics in row.get("layers", {}).items():
                        if metrics.get("surrogate") == "reste":
                            if not math.isclose(float(metrics.get("reste_order", float("nan"))), expected_orders[line_number - 1], rel_tol=0.0, abs_tol=1e-12):
                                errors.append(f"ReSTE layer order mismatch at epoch {line_number}, layer {layer}")
                            if not math.isclose(float(metrics.get("reste_threshold", float("nan"))), threshold, rel_tol=0.0, abs_tol=1e-12):
                                errors.append(f"ReSTE threshold mismatch at epoch {line_number}, layer {layer}")
                            if not math.isclose(float(metrics.get("reste_interval", float("nan"))), interval, rel_tol=0.0, abs_tol=1e-12):
                                errors.append(f"ReSTE interval mismatch at epoch {line_number}, layer {layer}")

    identity = {
        "seed": test.get("seed"),
        "surrogate": test.get("surrogate"),
        "split_hash": split.get("indices_sha256"),
        "split_seed": split.get("split_seed"),
    }
    return identity, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", required=True, type=Path)
    parser.add_argument(
        "--required-methods", nargs="+", default=["ste", "dsh"],
        help="Methods that must form a complete paired seed set (for example: dsh reste).",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        help="Require all listed seeds. Default: 2026–2045, or observed seeds with --include-invalid.",
    )
    parser.add_argument(
        "--include-invalid", action="store_true",
        help="Audit smoke/incomplete runs without rejecting protocol_valid=false",
    )
    args = parser.parse_args()

    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    expected = set(args.seeds or ([] if args.include_invalid else range(2026, 2046)))
    run_dirs = sorted({path.parent for name in ("run_manifest.json", "test_metrics.json")
                       for path in args.experiment_dir.rglob(name)})
    if not run_dirs:
        print(f"FAIL: no runs found below {args.experiment_dir}")
        return 2

    identities = []
    failures = 0
    for run_dir in run_dirs:
        try:
            identity, errors = audit_run(run_dir, args.include_invalid)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            identity, errors = None, [f"invalid run data: {exc}"]
        print(f"{'PASS' if not errors else 'FAIL'}: {run_dir}")
        for error in errors:
            print(f"  - {error}")
        failures += bool(errors)
        if not errors and identity is not None and (args.seeds is None or identity["seed"] in expected):
            identities.append(identity)

    required_methods = set(args.required_methods)
    if len(required_methods) < 2:
        parser.error("--required-methods must contain at least two distinct methods")

    by_seed = defaultdict(dict)
    for identity in identities:
        seed, method = identity["seed"], identity["surrogate"]
        if method in by_seed[seed]:
            print(f"FAIL: duplicate run for seed {seed}, method {method}")
            failures += 1
        by_seed[seed][method] = identity
    missing_seeds = expected.difference(by_seed)
    if missing_seeds:
        print(f"FAIL: missing seeds {sorted(missing_seeds)}")
        failures += 1
    if expected and set(by_seed) - expected:
        print(f"FAIL: unexpected seeds {sorted(set(by_seed) - expected)}")
        failures += 1
    complete_pairs = 0
    for seed, pair in sorted(by_seed.items()):
        if not required_methods.issubset(pair):
            missing = sorted(required_methods - set(pair))
            print(f"FAIL: seed {seed} is missing required methods {missing}")
            failures += 1
        else:
            complete_pairs += 1
            split_hashes = {pair[method]["split_hash"] for method in required_methods}
            if len(split_hashes) != 1:
                print(f"FAIL: seed {seed} uses different validation splits across {sorted(required_methods)}")
                failures += 1

    split_pairs = {(item["split_seed"], item["split_hash"]) for item in identities}
    if len(split_pairs) != 1:
        print(f"FAIL: runs do not share one fixed split; found {len(split_pairs)} split identities")
        failures += 1

    print(f"\nAudited {len(run_dirs)} runs and {complete_pairs} complete {sorted(required_methods)} seed pairs.")
    if failures:
        print(f"Protocol audit FAILED with {failures} failing checks.")
        return 1
    print("Protocol audit PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
