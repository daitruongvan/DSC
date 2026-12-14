from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

try:
    from scipy import stats
except ImportError:
    stats = None


ROOT = Path(__file__).resolve().parent
REPO_CONFIG = {
    "dsh-mlp-mnist": {"trainer": "train_one_run.py", "epochs": 500, "batch": 64, "eval_batch": 128, "lr": 4e-4, "weight_decay": 0.0, "scheduler": "constant", "min_lr": 0.0},
    "dsh-lenet-mnist": {"trainer": "train_one_run.py", "epochs": 500, "batch": 64, "eval_batch": 128, "lr": 4e-4, "weight_decay": 0.0, "scheduler": "constant", "min_lr": 0.0},
    "dsh-resnet18-cifar10": {"trainer": "train_one_run.py", "epochs": 500, "batch": 512, "eval_batch": 512, "lr": 1e-4, "weight_decay": 5e-5, "scheduler": "cosine", "min_lr": 0.0},
}[ROOT.name]


def parse_args():
    p = argparse.ArgumentParser(description="Paired STE/DSH runner for the review-ready protocol")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(2026, 2046)))
    p.add_argument("--surrogates", nargs="+", choices=["ste", "dsh", "reste"], default=["ste", "dsh"])
    p.add_argument("--epochs", type=int, default=REPO_CONFIG["epochs"])
    p.add_argument("--batch-size", type=int, default=REPO_CONFIG["batch"])
    p.add_argument("--eval-batch-size", type=int, default=REPO_CONFIG["eval_batch"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=ROOT.parent / "data")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "review_protocol")
    p.add_argument("--split-seed", type=int, default=1729)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--lr", type=float, default=REPO_CONFIG["lr"])
    p.add_argument("--weight-decay", type=float, default=REPO_CONFIG["weight_decay"])
    p.add_argument("--lr-scheduler", choices=["cosine", "step", "constant"], default=REPO_CONFIG["scheduler"])
    p.add_argument("--min-lr", type=float, default=REPO_CONFIG["min_lr"])
    p.add_argument("--dsh-alpha-init", type=float, default=0.03)
    p.add_argument("--dsh-eta", type=float, default=0.002)
    p.add_argument("--dsh-ema-decay", type=float, default=0.9)
    p.add_argument("--dsh-last-eta-mult", type=float, default=0.7)
    p.add_argument("--reste-o-end", type=float, default=3.0)
    p.add_argument("--reste-threshold", type=float, default=1.5)
    p.add_argument("--reste-interval", type=float, default=0.1)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--restart-incomplete", action="store_true", help="Delete and rerun only incomplete runs; keep completed runs")
    p.add_argument("--smoke", action="store_true", help="Two epochs and one batch; outputs are marked protocol-invalid")
    p.add_argument("--no-cuda", action="store_true")
    return p.parse_args()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def expected_run_args(args, surrogate: str, seed: int) -> dict:
    """Manifest fields that must match before a seed may be resumed/skipped."""
    expected = {
        "epochs": 2 if args.smoke else args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "num_workers": args.num_workers,
        "seed": seed,
        "split_seed": args.split_seed,
        "val_size": args.val_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler": args.lr_scheduler,
        "min_lr": args.min_lr,
        "surrogate": surrogate,
        "dsh_alpha_init": args.dsh_alpha_init,
        "dsh_eta": args.dsh_eta,
        "dsh_ema_decay": args.dsh_ema_decay,
        "dsh_last_eta_mult": args.dsh_last_eta_mult,
        "limit_train_batches": 1 if args.smoke else 0,
        "limit_eval_batches": 1 if args.smoke else 0,
        "no_cuda": args.no_cuda,
    }
    if surrogate == "reste":
        expected.update({
            "reste_o_end": args.reste_o_end,
            "reste_threshold": args.reste_threshold,
            "reste_interval": args.reste_interval,
        })
    return expected


def _same_manifest_value(actual, expected) -> bool:
    if isinstance(expected, float):
        try:
            return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-15)
        except (TypeError, ValueError):
            return False
    return actual == expected


def is_complete(run_dir: Path, epochs: int, smoke: bool, expected_args: dict | None = None) -> bool:
    required = [run_dir / "epoch_metrics.jsonl", run_dir / "best_by_validation.pt", run_dir / "test_metrics.json", run_dir / "split_manifest.json", run_dir / "run_manifest.json"]
    if not all(path.exists() for path in required):
        return False
    try:
        rows = read_jsonl(required[0])
        test = read_json(required[2])
        manifest = read_json(required[4])
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    expected = 2 if smoke else epochs
    protocol_valid = not smoke
    if len(rows) != expected or [int(row.get("epoch", -1)) for row in rows] != list(range(1, expected + 1)):
        return False
    if int(test.get("test_evaluations", 0)) != 1 or bool(test.get("protocol_valid")) != protocol_valid:
        return False
    if bool(manifest.get("protocol_valid")) != protocol_valid:
        return False
    if manifest.get("selection_metric") != "validation_accuracy":
        return False
    if manifest.get("test_policy") != "evaluate selected checkpoint once after training":
        return False
    recorded_args = manifest.get("args", {})
    if expected_args and any(not _same_manifest_value(recorded_args.get(key), value) for key, value in expected_args.items()):
        return False
    if expected_args:
        for key in ("seed", "split_seed", "surrogate"):
            if not _same_manifest_value(test.get(key), expected_args[key]):
                return False
    selected_epoch = int(test.get("selected_epoch", -1))
    selected_rows = [row for row in rows if int(row.get("epoch", -1)) == selected_epoch and row.get("selected_as_best") is True]
    if len(selected_rows) != 1:
        return False
    selected = selected_rows[0]["validation"]
    return (
        test.get("checkpoint_selected_by") == "validation_accuracy"
        and _same_manifest_value(test.get("selected_validation_accuracy"), float(selected["accuracy"]))
        and _same_manifest_value(test.get("selected_validation_loss"), float(selected["loss"]))
    )


def command_for(args, surrogate: str, seed: int, run_dir: Path) -> list[str]:
    epochs = 2 if args.smoke else args.epochs
    command = [
        sys.executable, str(ROOT / REPO_CONFIG["trainer"]),
        "--run-dir", str(run_dir), "--data-root", str(args.data_root),
        "--epochs", str(epochs), "--batch-size", str(args.batch_size), "--eval-batch-size", str(args.eval_batch_size),
        "--num-workers", str(args.num_workers), "--seed", str(seed), "--split-seed", str(args.split_seed), "--val-size", str(args.val_size),
        "--lr", str(args.lr), "--weight-decay", str(args.weight_decay), "--lr-scheduler", args.lr_scheduler, "--min-lr", str(args.min_lr),
        "--surrogate", surrogate, "--dsh-alpha-init", str(args.dsh_alpha_init), "--dsh-eta", str(args.dsh_eta),
        "--dsh-ema-decay", str(args.dsh_ema_decay), "--dsh-last-eta-mult", str(args.dsh_last_eta_mult),
        "--reste-o-end", str(args.reste_o_end), "--reste-threshold", str(args.reste_threshold),
        "--reste-interval", str(args.reste_interval),
    ]
    if args.smoke:
        command += ["--limit-train-batches", "1", "--limit-eval-batches", "1"]
    if args.no_cuda:
        command.append("--no-cuda")
    return command


def run_one(command: list[str], log_path: Path):
    start = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND:\n" + " ".join(command) + "\n\n")
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Training failed; see {log_path}")
    return time.time() - start


def stat(values: list[float]):
    n = len(values); mean = statistics.fmean(values); sd = statistics.stdev(values) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n) if stats is not None and n > 1 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "ci95": [mean - half, mean + half]}


def paired(ste: list[float], dsh: list[float]):
    delta = [b - a for a, b in zip(ste, dsh)]; result = stat(delta); sd = result["sd"]
    result["deltas"] = delta; result["cohen_dz"] = result["mean"] / sd if sd else float("inf")
    if stats is not None and len(delta) > 1:
        w = stats.wilcoxon(delta, method="auto"); t = stats.ttest_rel(dsh, ste)
        result.update({"wilcoxon_stat": float(w.statistic), "wilcoxon_p": float(w.pvalue), "paired_t_stat": float(t.statistic), "paired_t_p": float(t.pvalue)})
    return result


def summarize(out_dir: Path, seeds: list[int]):
    runs = {"ste": {}, "dsh": {}, "reste": {}}
    for surrogate in runs:
        for seed in seeds:
            run_dir = out_dir / surrogate / f"seed_{seed}"
            test_path = run_dir / "test_metrics.json"
            epoch_path = run_dir / "epoch_metrics.jsonl"
            if not test_path.exists() or not epoch_path.exists():
                continue
            test = read_json(test_path); epochs = read_jsonl(epoch_path)
            if not test.get("protocol_valid", False):
                continue
            runs[surrogate][seed] = {"test": test, "epochs": epochs, "run_dir": str(run_dir)}
    paired_seeds = sorted(set(runs["ste"]) & set(runs["dsh"]))
    metrics = {
        "selected_test_accuracy": lambda item: float(item["test"]["test"]["accuracy"]),
        "selected_validation_accuracy": lambda item: float(item["test"]["selected_validation_accuracy"]),
        "selected_epoch": lambda item: float(item["test"]["selected_epoch"]),
    }
    reste_paired_seeds = sorted(set(runs["reste"]) & set(runs["dsh"]))
    summary = {
        "paired_seeds": paired_seeds,
        "reste_paired_seeds": reste_paired_seeds,
        "runs": runs,
        "metrics": {},
        "reste_metrics": {},
    }
    for name, getter in metrics.items():
        ste = [getter(runs["ste"][seed]) for seed in paired_seeds]; dsh = [getter(runs["dsh"][seed]) for seed in paired_seeds]
        if ste:
            summary["metrics"][name] = {"ste": stat(ste), "dsh": stat(dsh), "paired": paired(ste, dsh)}
        reste = [getter(runs["reste"][seed]) for seed in reste_paired_seeds]
        dsh_reste = [getter(runs["dsh"][seed]) for seed in reste_paired_seeds]
        if reste:
            summary["reste_metrics"][name] = {
                "reste": stat(reste),
                "dsh": stat(dsh_reste),
                "paired": paired(reste, dsh_reste),
            }
    return summary


def markdown(summary) -> str:
    lines = ["# Review-protocol paired summary", "", f"Valid paired seeds: `{summary['paired_seeds']}`", "", "| Metric | STE mean ± SD | DSH mean ± SD | Mean paired delta | Delta 95% CI | Wilcoxon p | Paired t p | Cohen dz |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, item in summary["metrics"].items():
        p = item["paired"]; ci = p["ci95"]
        lines.append(f"| {name} | {item['ste']['mean']:.4f} ± {item['ste']['sd']:.4f} | {item['dsh']['mean']:.4f} ± {item['dsh']['sd']:.4f} | {p['mean']:+.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {p.get('wilcoxon_p', float('nan')):.4f} | {p.get('paired_t_p', float('nan')):.4f} | {p['cohen_dz']:.4f} |")
    if summary["reste_metrics"]:
        lines += ["", f"Valid DSH/ReSTE paired seeds: `{summary['reste_paired_seeds']}`", "", "| Metric | ReSTE mean ± SD | DSH mean ± SD | Mean DSH−ReSTE delta | Delta 95% CI | Wilcoxon p | Paired t p | Cohen dz |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, item in summary["reste_metrics"].items():
            p = item["paired"]; ci = p["ci95"]
            lines.append(f"| {name} | {item['reste']['mean']:.4f} ± {item['reste']['sd']:.4f} | {item['dsh']['mean']:.4f} ± {item['dsh']['sd']:.4f} | {p['mean']:+.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {p.get('wilcoxon_p', float('nan')):.4f} | {p.get('paired_t_p', float('nan')):.4f} | {p['cohen_dz']:.4f} |")
    lines += ["", "Test accuracy is evaluated once per run, after checkpoint selection by validation accuracy.", ""]
    return "\n".join(lines)


def main():
    args = parse_args(); out_dir = args.out_dir.resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.surrogates)) != len(args.surrogates):
        raise ValueError("Seeds and methods must be unique")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"protocol_schema": 2, "pairing": "STE and DSH share seed and fixed split", "test_policy": "one evaluation after validation selection"})
    if not args.overwrite and not args.summary_only:
        for seed in args.seeds:
            for surrogate in args.surrogates:
                run_dir = out_dir / surrogate / f"seed_{seed}"
                if (run_dir / "test_metrics.json").exists():
                    expected = expected_run_args(args, surrogate, seed)
                    if not is_complete(run_dir, args.epochs, args.smoke, expected):
                        raise RuntimeError(f"Existing result failed validation: {run_dir}. Choose a new --out-dir.")
    if not args.summary_only:
        write_json(out_dir / "experiment_config.json", config)
        for seed in args.seeds:
            for surrogate in args.surrogates:
                run_dir = out_dir / surrogate / f"seed_{seed}"
                expected_args = expected_run_args(args, surrogate, seed)
                if is_complete(run_dir, args.epochs, args.smoke, expected_args) and not args.overwrite:
                    print(f"[skip] {surrogate} seed={seed}"); continue
                if run_dir.exists():
                    if not args.overwrite and (run_dir / "test_metrics.json").exists():
                        raise RuntimeError(f"Existing result failed validation: {run_dir}. Choose a new --out-dir.")
                    if not (args.overwrite or args.restart_incomplete):
                        raise RuntimeError(f"Incomplete run exists: {run_dir}; inspect it or pass --restart-incomplete")
                    shutil.rmtree(run_dir)
                elapsed = run_one(command_for(args, surrogate, seed, run_dir), run_dir / "train.log")
                print(f"[done] {surrogate} seed={seed} in {elapsed / 60:.2f} min")
    summary = summarize(out_dir, args.seeds)
    write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(markdown(summary), encoding="utf-8")
    with (out_dir / "paired_test_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["seed", "ste_test_accuracy", "dsh_test_accuracy", "delta"])
        for seed in summary["paired_seeds"]:
            ste = summary["runs"]["ste"][seed]["test"]["test"]["accuracy"]; dsh = summary["runs"]["dsh"][seed]["test"]["test"]["accuracy"]
            writer.writerow([seed, ste, dsh, dsh - ste])
    if summary["reste_paired_seeds"]:
        with (out_dir / "paired_dsh_vs_reste_test_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle); writer.writerow(["seed", "reste_test_accuracy", "dsh_test_accuracy", "dsh_minus_reste"])
            for seed in summary["reste_paired_seeds"]:
                reste = summary["runs"]["reste"][seed]["test"]["test"]["accuracy"]
                dsh = summary["runs"]["dsh"][seed]["test"]["test"]["accuracy"]
                writer.writerow([seed, reste, dsh, dsh - reste])
    print(markdown(summary))


if __name__ == "__main__":
    main()
