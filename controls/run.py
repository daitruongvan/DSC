"""Run a controls experiment from the repository root."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from protocol import (ROOT, SEEDS, OUTPUTS, WORKERS, accuracy_specs, matched_schedule,
                      read, timing_specs)


def launch(args, run, model, family, seed, eta, alpha, method='dsh'):
    epochs = 21 if family == 'timing' else 2 if args.smoke else 500
    workers = 0 if args.smoke else WORKERS[model]
    if args.dry_run:
        print(model, family, run, seed, epochs, method, eta, alpha, workers)
        return
    config = dict(model=model, family=family, seed=seed, eta=eta, alpha=alpha,
                  method=method, epochs=epochs, workers=workers, smoke=args.smoke)
    done = run / 'completed.json'
    if done.is_file() and read(done) == config and (run / 'test_metrics.json').is_file():
        print('Completed:', run)
        return
    if run.exists():
        raise SystemExit(f'Existing or incomplete run: {run}. Preserve it and choose a fresh --outputs directory.')
    base = ROOT / 'controls'
    if family in ('fixed', 'linear', 'identity'):
        cmd = [base / 'window_adapter.py', '--model', model, '--kind', family]
    else:
        mode = {'matched': 'openloop', 'timing': 'overhead', 'sensitivity': 'dsc'}[family]
        cmd = [base / 'primary_adapter.py', '--model', model, '--mode', mode]
        if family == 'matched':
            schedule = matched_schedule(model)
            path = run.parent / 'linear_schedule.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and read(path) != schedule:
                raise SystemExit(f'Different schedule already present: {path}')
            if not path.exists():
                path.write_text(json.dumps(schedule, indent=2) + '\n', encoding='utf-8', newline='\n')
            cmd += ['--schedule-file', path]
    cmd += ['--run-dir', run, '--seed', seed, '--epochs', epochs, '--num-workers', workers,
            '--data-root', args.data_root.resolve(), '--surrogate', method,
            '--dsh-eta', eta, '--dsh-alpha-init', alpha]
    if args.smoke:
        cmd += ['--no-cuda', '--limit-train-batches', 1, '--limit-eval-batches', 1]
    print('Starting:', run, flush=True)
    run.mkdir(parents=True, exist_ok=False)
    with (run / 'train.log').open('w', encoding='utf-8') as log:
        with subprocess.Popen([sys.executable, '-u', *map(str, cmd)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors='replace') as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            if child.wait():
                raise SystemExit(f"Training failed. See {run / 'train.log'}")
    test = read(run / 'test_metrics.json')
    if test['protocol_valid'] == args.smoke or test['test_evaluations'] != 1:
        raise RuntimeError(f'Invalid run: {run}')
    if family == 'identity' and not args.smoke:
        if (test['selected_epoch'], test['test']['accuracy']) != (10, 95.75):
            raise RuntimeError('Identity check differs from the reference (epoch 10, 95.75%).')
    done.write_text(json.dumps(config, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=WORKERS, required=True)
    p.add_argument('--job', choices=['matched', 'linear', 'fixed', 'sensitivity', 'identity', 'timing'], required=True)
    p.add_argument('--data-root', type=Path, default=Path('/workspace/data'))
    p.add_argument('--outputs', type=Path, default=OUTPUTS)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    jobs = [s for s in accuracy_specs() if s[:2] == (args.model, args.job)]
    if args.job == 'identity' and args.model == 'mlp':
        jobs = [('mlp', 'identity', 'identity', 0., 1.)]
    if not jobs and args.job != 'timing':
        p.error('No such model and job combination in the study.')
    if args.smoke and args.job == 'timing':
        p.error('Timing requires a full CUDA run.')
    if not args.dry_run and not args.smoke:
        import torch
        if not torch.cuda.is_available():
            p.error('Use a CUDA GPU for full runs or --smoke for a CPU check.')
    root = args.outputs.resolve() / ('smoke' if args.smoke else '') / args.model
    if args.job == 'timing':
        for model, repeat, method in timing_specs():
            if model == args.model:
                launch(args, root / 'timing' / f'repeat_{repeat}' / method, model,
                       'timing', 2026, 0.002, 0.03, 'ste' if method == 'ste' else 'dsh')
    for model, family, variant, eta, alpha in jobs[:1] if args.smoke else jobs:
        for seed in [2026] if args.smoke or family == 'identity' else SEEDS:
            launch(args, root / variant / f'seed_{seed}', model, family, seed, eta, alpha)


if __name__ == '__main__':
    main()
