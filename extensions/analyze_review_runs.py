from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def nested(row, path: str):
    value = row
    for key in path.split("."):
        value = value[key]
    return float(value)


def ci95(values: np.ndarray):
    mean = np.nanmean(values, axis=0)
    if values.shape[0] < 2:
        return mean, np.full_like(mean, np.nan)
    half = 1.96 * np.nanstd(values, axis=0, ddof=1) / math.sqrt(values.shape[0])
    return mean, half


def main():
    p = argparse.ArgumentParser(description="Create reviewer-facing trajectory plots from review protocol logs")
    p.add_argument("--experiment-dir", type=Path, required=True)
    p.add_argument("--layer", required=True, help="Target layer, e.g. fc2 or fc")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--include-invalid", action="store_true", help="Allow smoke/incomplete diagnostic runs")
    args = p.parse_args()
    experiment = args.experiment_dir.resolve()
    out = (args.out_dir or experiment / "analysis").resolve()
    out.mkdir(parents=True, exist_ok=True)

    runs = {"ste": [], "dsh": []}
    for surrogate in runs:
        root = experiment / surrogate
        if not root.exists():
            continue
        for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            manifest_path = run_dir / "run_manifest.json"
            metrics_path = run_dir / "epoch_metrics.jsonl"
            test_path = run_dir / "test_metrics.json"
            if not all(path.exists() for path in (manifest_path, metrics_path, test_path)):
                continue
            manifest = read_json(manifest_path)
            if not args.include_invalid and not manifest.get("protocol_valid", False):
                continue
            rows = read_jsonl(metrics_path)
            if rows and args.layer not in rows[0].get("layers", {}):
                raise KeyError(f"Layer {args.layer!r} not found in {run_dir}")
            runs[surrogate].append({"dir": run_dir, "rows": rows, "test": read_json(test_path)})

    fields = [
        ("Validation accuracy", "validation.accuracy"),
        ("Training loss", "train.loss"),
        ("Learning rate", "lr_used"),
        (f"{args.layer}: alpha", f"layers.{args.layer}.alpha"),
        (f"{args.layer}: flip EMA", f"layers.{args.layer}.flip_ema"),
        (f"{args.layer}: normalized gradient", f"layers.{args.layer}.grad_norm"),
        (f"{args.layer}: gradient EMA", f"layers.{args.layer}.grad_ema"),
        (f"{args.layer}: gradient reference", f"layers.{args.layer}.grad_ref"),
        (f"{args.layer}: repeated-flip fraction", f"layers.{args.layer}.repeated_flip_frac"),
    ]

    long_rows = []
    for surrogate, items in runs.items():
        for item in items:
            seed = item["test"]["seed"]
            for row in item["rows"]:
                record = {"surrogate": surrogate, "seed": seed, "epoch": row["epoch"]}
                for label, field in fields:
                    record[field] = nested(row, field)
                long_rows.append(record)
    with (out / "trajectory_long.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["surrogate", "seed", "epoch"] + [field for _, field in fields]
        writer = csv.DictWriter(handle, fieldnames=fieldnames); writer.writeheader(); writer.writerows(long_rows)

    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    colors = {"ste": "tab:blue", "dsh": "tab:orange"}
    for axis, (label, field) in zip(axes.flat, fields):
        for surrogate, items in runs.items():
            if not items:
                continue
            length = min(len(item["rows"]) for item in items)
            values = np.array([[nested(row, field) for row in item["rows"][:length]] for item in items], dtype=float)
            epochs = np.arange(1, length + 1)
            for series in values:
                axis.plot(epochs, series, color=colors[surrogate], alpha=0.15, linewidth=0.8)
            mean, half = ci95(values)
            axis.plot(epochs, mean, color=colors[surrogate], label=f"{surrogate.upper()} mean", linewidth=1.8)
            if np.isfinite(half).any():
                axis.fill_between(epochs, mean - half, mean + half, color=colors[surrogate], alpha=0.2)
        axis.set_title(label); axis.set_xlabel("Epoch"); axis.grid(alpha=0.25)
    axes.flat[0].legend()
    fig.suptitle(f"Review-protocol trajectories — layer {args.layer}")
    fig.savefig(out / "review_trajectories.png", dpi=200)
    plt.close(fig)
    (out / "analysis_manifest.json").write_text(json.dumps({"experiment_dir": str(experiment), "layer": args.layer, "included_runs": {key: [item['test']['seed'] for item in value] for key, value in runs.items()}, "outputs": ["trajectory_long.csv", "review_trajectories.png"]}, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
