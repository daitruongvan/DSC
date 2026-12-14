"""Extract DSC boundary diagnostics and the endpoints for the matched schedule."""
import argparse
import json
from pathlib import Path
from statistics import mean

from protocol import REFERENCE, write_csv


def history(runs, seed, method):
    path = runs / method / f'seed_{seed}' / 'epoch_metrics.jsonl'
    with path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if [r['epoch'] for r in rows] != list(range(1, 501)) or not all(
            r['seed'] == seed and r['surrogate'] == method for r in rows):
        raise ValueError(f'Unexpected {method} history: {path}')
    return rows[-50:]


def extract(primary, destination, diagnostics=False):
    tail, endpoints, paired = [], [], []
    for model in ('mlp', 'lenet', 'resnet18'):
        folder = 'dsh-resnet18-cifar10' if model == 'resnet18' else f'dsh-{model}-mnist'
        layers = ('fc',) if model == 'resnet18' else ('fc1', 'fc2')
        label = {'mlp': 'MLP--MNIST', 'lenet': 'LeNet--MNIST', 'resnet18': 'ResNet18--CIFAR-10'}[model]
        runs = primary / folder / 'outputs' / 'review_protocol'
        if not runs.is_dir():
            runs = primary / folder
        for seed in range(2026, 2046):
            rows = history(runs, seed, 'dsh')
            if diagnostics:
                for method, values in [('ste', history(runs, seed, 'ste')), ('dsh', rows)]:
                    metrics = {k: mean(r['layers'][layers[-1]][k] for r in values)
                               for k in ('flip_ema', 'grad_ema', 'repeated_flip_frac')}
                    paired.append(dict(benchmark=label, seed=seed, method=method, layer=layers[-1], **metrics))
            for layer in layers:
                values = [r['layers'][layer]['alpha'] for r in rows]
                tail.append(dict(model=model, seed=seed, layer=layer, mean_alpha_451_500=mean(values)))
            if model != 'resnet18' and seed in REFERENCE:
                endpoints.append(dict(model=model, seed=seed,
                                      **{k: rows[-1]['layers'][k]['alpha'] for k in layers}))
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / 'boundary_means.csv', tail)
    write_csv(destination / 'reference_endpoints.csv', endpoints)
    if diagnostics:
        write_csv(destination / 'diagnostics_per_seed.csv', paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--primary', type=Path, required=True, help='Root of the primary experiments')
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--diagnostics', action='store_true', help='Also read STE runs for Table 5')
    opts = parser.parse_args()
    extract(opts.primary, opts.destination, opts.diagnostics)
