"""Check existing primary runs before updating any experiment files."""
import json

from extensions.validate_protocol_outputs import audit_run


def expected_args(args, model, seed, method):
    keys = ("batch_size", "eval_batch_size", "num_workers", "split_seed", "val_size",
            "lr", "weight_decay", "lr_scheduler", "min_lr", "dsh_alpha_init", "dsh_eta",
            "dsh_ema_decay", "dsh_last_eta_mult", "no_cuda")
    expected = {key: getattr(args, key) for key in keys}
    expected.update(seed=seed, surrogate=method, epochs=2 if args.smoke else args.epochs,
                    limit_train_batches=int(args.smoke), limit_eval_batches=int(args.smoke),
                    input_threshold=127)
    if model == "dsh-resnet18-cifar10":
        expected.update(input_mode="normalized", benchmark_mode="full_binary")
    return expected


def completed_runs(out_dir, args, model):
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique")
    complete = set()
    if args.overwrite and not args.summary_only:
        return complete
    split_hash = None
    for seed in args.seeds:
        for method in ("ste", "dsh"):
            run = out_dir / method / f"seed_{seed}"
            if not run.exists():
                if args.summary_only:
                    raise RuntimeError(f"Missing run: {run}")
                continue
            manifest = run / "run_manifest.json"
            if manifest.exists():
                recorded = json.loads(manifest.read_text(encoding="utf-8"))
                expected = expected_args(args, model, seed, method)
                mismatch = [k for k, v in expected.items() if recorded["args"].get(k) != v]
                valid = not args.smoke
                if mismatch or recorded.get("protocol_valid") is not valid:
                    raise RuntimeError(f"Different configuration in {run}: {mismatch or 'protocol_valid'}. "
                                       "Choose a new --out-dir.")
                if recorded.get("experiment_mode") or recorded["args"].get("experiment_mode"):
                    raise RuntimeError(f"Control run cannot be reused as a primary run: {run}")
            elif any(p.name != "train.log" for p in run.iterdir()):
                raise RuntimeError(f"Unidentified artifacts without a run manifest: {run}")
            if not (run / "test_metrics.json").exists():
                if not args.summary_only and args.restart_incomplete:
                    continue
                raise RuntimeError(f"Incomplete run: {run}")
            identity, errors = audit_run(run, include_invalid=args.smoke)
            if errors:
                raise RuntimeError(f"Cannot reuse {run}: {'; '.join(errors)}")
            test = json.loads((run / "test_metrics.json").read_text(encoding="utf-8"))["test"]
            if not 0 <= test["accuracy"] <= 100 or (not args.smoke and test["samples"] != 10000):
                raise RuntimeError(f"Invalid test result: {run}")
            if split_hash is not None and identity["split_hash"] != split_hash:
                raise RuntimeError(f"Different validation split in {run}")
            split_hash = identity["split_hash"]
            complete.add(run)
    return complete
