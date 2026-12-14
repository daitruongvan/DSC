from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VARIANTS = [
    "flip_only",
    "grad_only",
    "additive_score",
    "no_ema",
    "no_reference",
    "ema_reference",
    "fixed_alpha",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reduced five-seed LeNet DSH ablation runner")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(2026, 2031)))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "review_protocol_ablation")
    parser.add_argument("--split-seed", type=int, default=1729)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dsh-alpha-init", type=float, default=0.03)
    parser.add_argument("--dsh-eta", type=float, default=0.002)
    parser.add_argument("--dsh-ema-decay", type=float, default=0.9)
    parser.add_argument("--dsh-last-eta-mult", type=float, default=0.7)
    parser.add_argument("--restart-incomplete", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def expected_args(args: argparse.Namespace, variant: str, seed: int) -> dict:
    return {
        "epochs": 2 if args.smoke else args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "num_workers": args.num_workers,
        "seed": seed,
        "split_seed": args.split_seed,
        "val_size": args.val_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler": "constant",
        "min_lr": 0.0,
        "surrogate": "dsh",
        "dsh_variant": variant,
        "dsh_alpha_init": args.dsh_alpha_init,
        "dsh_eta": args.dsh_eta,
        "dsh_ema_decay": args.dsh_ema_decay,
        "dsh_last_eta_mult": args.dsh_last_eta_mult,
        "limit_train_batches": 1 if args.smoke else 0,
        "limit_eval_batches": 1 if args.smoke else 0,
        "no_cuda": args.no_cuda,
    }


def same(actual, expected) -> bool:
    if isinstance(expected, float):
        try:
            return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-15)
        except (TypeError, ValueError):
            return False
    return actual == expected


def is_complete(run_dir: Path, expected: dict, smoke: bool) -> bool:
    required = [
        run_dir / "epoch_metrics.jsonl",
        run_dir / "best_by_validation.pt",
        run_dir / "test_metrics.json",
        run_dir / "split_manifest.json",
        run_dir / "run_manifest.json",
    ]
    if not all(path.is_file() for path in required):
        return False
    try:
        rows = read_jsonl(required[0])
        test = read_json(required[2])
        manifest = read_json(required[4])
    except Exception:
        return False
    epochs = int(expected["epochs"])
    if [int(row.get("epoch", -1)) for row in rows] != list(range(1, epochs + 1)):
        return False
    if any(row.get("dsh_variant") != expected["dsh_variant"] for row in rows):
        return False
    protocol_valid = not smoke
    if bool(manifest.get("protocol_valid")) != protocol_valid or bool(test.get("protocol_valid")) != protocol_valid:
        return False
    if int(test.get("test_evaluations", 0)) != 1:
        return False
    if test.get("checkpoint_selected_by") != "validation_accuracy":
        return False
    if test.get("dsh_variant") != expected["dsh_variant"]:
        return False
    recorded = manifest.get("args", {})
    if any(not same(recorded.get(key), value) for key, value in expected.items()):
        return False
    return True


def command_for(args: argparse.Namespace, variant: str, seed: int, run_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "train_one_run.py"),
        "--run-dir", str(run_dir),
        "--data-root", str(args.data_root),
        "--epochs", str(2 if args.smoke else args.epochs),
        "--batch-size", str(args.batch_size),
        "--eval-batch-size", str(args.eval_batch_size),
        "--num-workers", str(args.num_workers),
        "--seed", str(seed),
        "--split-seed", str(args.split_seed),
        "--val-size", str(args.val_size),
        "--lr", str(args.lr),
        "--weight-decay", str(args.weight_decay),
        "--lr-scheduler", "constant",
        "--min-lr", "0",
        "--surrogate", "dsh",
        "--dsh-variant", variant,
        "--dsh-alpha-init", str(args.dsh_alpha_init),
        "--dsh-eta", str(args.dsh_eta),
        "--dsh-ema-decay", str(args.dsh_ema_decay),
        "--dsh-last-eta-mult", str(args.dsh_last_eta_mult),
    ]
    if args.smoke:
        command += ["--limit-train-batches", "1", "--limit-eval-batches", "1", "--overwrite-run"]
    if args.no_cuda:
        command.append("--no-cuda")
    return command


def run_one(command: list[str], log_path: Path) -> float:
    started = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND:\n" + " ".join(command) + "\n\n")
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Training failed; see {log_path}")
    return time.time() - started


def main() -> None:
    args = parse_args()
    if len(args.seeds) != len(set(args.seeds)) or len(args.variants) != len(set(args.variants)):
        raise SystemExit("Seeds and variants must be unique")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "protocol_schema": 2,
        "package": "C_ABLATION_REDUCED",
        "primary_endpoint": "one-time test accuracy of validation-selected checkpoint",
        "reference": "full DSH, same seeds, reused from outputs/review_protocol/dsh",
    })
    for seed in args.seeds:
        for variant in args.variants:
            run_dir = out_dir / variant / f"seed_{seed}"
            if (run_dir / "test_metrics.json").exists():
                if not is_complete(run_dir, expected_args(args, variant, seed), args.smoke):
                    raise RuntimeError(f"Existing result failed validation: {run_dir}. Choose a new --out-dir.")
    write_json(out_dir / "experiment_config.json", config)
    for seed in args.seeds:
        for variant in args.variants:
            run_dir = out_dir / variant / f"seed_{seed}"
            expected = expected_args(args, variant, seed)
            if is_complete(run_dir, expected, args.smoke):
                print(f"[skip] {variant} seed={seed}")
                continue
            if run_dir.exists():
                if (run_dir / "test_metrics.json").exists():
                    raise RuntimeError(f"Existing result failed validation: {run_dir}. Choose a new --out-dir.")
                if not (args.restart_incomplete or args.smoke):
                    raise RuntimeError(f"Incomplete run exists: {run_dir}; inspect it or pass --restart-incomplete")
                shutil.rmtree(run_dir)
            elapsed = run_one(command_for(args, variant, seed, run_dir), run_dir / "train.log")
            print(f"[done] {variant} seed={seed} in {elapsed / 60:.2f} min")


if __name__ == "__main__":
    main()
