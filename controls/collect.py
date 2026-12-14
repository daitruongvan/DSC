"""Extract only the quantities needed for Tables 6–9."""
import argparse
import json
import math
from pathlib import Path

from protocol import (OUTPUTS, SEEDS, WORKERS, accuracy_specs, linear_boundary,
                      matched_schedule, read, timing_specs, write_csv)


def require(ok, path):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent run: {path}')


def validate(path, model, seed, method, epochs, eta, alpha):
    manifest = read(path / 'run_manifest.json')
    test = read(path / 'test_metrics.json')
    args = manifest['args']
    require(manifest['protocol_valid'] and test['protocol_valid'] and
            test['test_evaluations'] == 1 and test['checkpoint_selected_by'] == 'validation_accuracy' and
            test['seed'] == seed and test['split_seed'] == 1729 and test['test']['samples'] == 10000 and
            test['surrogate'] == args['surrogate'] == method, path)
    cifar = model == 'resnet18'
    expected = dict(seed=seed, epochs=epochs, num_workers=WORKERS[model], split_seed=1729,
                    val_size=5000, batch_size=512 if cifar else 64, lr=0.0001 if cifar else 0.0004,
                    lr_scheduler='cosine' if cifar else 'constant', weight_decay=5e-5 if cifar else 0,
                    dsh_eta=eta, dsh_alpha_init=alpha, dsh_ema_decay=0.9, dsh_last_eta_mult=0.7)
    for key, value in expected.items():
        require(args[key] == value, f'{path}: {key}')
    with (path / 'epoch_metrics.jsonl').open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    require([r['epoch'] for r in rows] == list(range(1, epochs + 1)), path)
    require(all(r['seed'] == seed and r['split_seed'] == 1729 for r in rows), path)
    best = max(rows, key=lambda r: r['validation']['accuracy'])
    require(best['epoch'] == test['selected_epoch'] and
            best['validation']['accuracy'] == test['selected_validation_accuracy'], path)
    return rows, test


def collect(destination, accuracy_path, timing_path):
    scores, timings = [], []
    for model, family, variant, eta, alpha in accuracy_specs():
        schedule = matched_schedule(model)['boundaries'] if family == 'matched' else None
        for seed in SEEDS:
            path = accuracy_path(model, family, variant, seed)
            rows, test = validate(path, model, seed, 'dsh', 500, eta, alpha)
            for i, row in enumerate(rows):
                if family == 'sensitivity':
                    require(test['experiment_mode'] == 'dsc', path)
                    continue
                for layer in ('fc1', 'fc2'):
                    state = row['layers'][layer]['controller_update']
                    require(state['feedback_used'] is False, path)
                    for j, key in [(i, 'alpha_before'), (i+1, 'alpha_after')]:
                        value = schedule[j][layer] if schedule else linear_boundary(j) if family == 'linear' else alpha
                        require(math.isclose(state[key], value, abs_tol=1e-12), path)
            scores.append(dict(model=model, family=family, variant=variant, seed=seed,
                               selected_epoch=test['selected_epoch'], accuracy=test['test']['accuracy']))
    for model, repeat, method in timing_specs():
        path = timing_path(model, repeat, method)
        surrogate = 'dsh' if method == 'dsc' else 'ste'
        validate(path, model, 2026, surrogate, 21, 0.002, 0.03)
        measured = read(path / 'overhead_metrics.json')
        require(measured['model'] == model and measured['surrogate'] == surrogate and
                measured['warmup_epochs'] == 1 and measured['measured_epochs'] == 20 and
                [r['epoch'] for r in measured['epochs']] == list(range(2, 22)), path)
        for row in measured['epochs']:
            timings.append(dict(model=model, gpu=measured['gpu'], seed=2026,
                                repeat=repeat, method=method, epoch=row['epoch'],
                                seconds=row['seconds'], peak_allocated_bytes=row['peak_allocated_bytes']))
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / 'accuracy.csv', scores)
    write_csv(destination / 'timing.csv', timings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outputs', type=Path, default=OUTPUTS)
    parser.add_argument('--destination', type=Path, required=True)
    opts = parser.parse_args()
    collect(opts.destination,
            lambda m, f, v, s: opts.outputs / m / v / f'seed_{s}',
            lambda m, r, v: opts.outputs / m / 'timing' / f'repeat_{r}' / v)
