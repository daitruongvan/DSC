"""Extract DSC boundary diagnostics and the endpoints for the matched schedule."""
import argparse
import json
from pathlib import Path
from statistics import mean

from protocol import REFERENCE, write_csv


def extract(primary, destination):
    tail, endpoints = [], []
    for model in ('mlp', 'lenet', 'resnet18'):
        folder = 'dsh-resnet18-cifar10' if model == 'resnet18' else f'dsh-{model}-mnist'
        layers = ('fc',) if model == 'resnet18' else ('fc1', 'fc2')
        for seed in range(2026, 2046):
            runs = primary / folder / 'outputs' / 'review_protocol'
            if not runs.is_dir():
                runs = primary / folder
            path = runs / 'dsh' / f'seed_{seed}' / 'epoch_metrics.jsonl'
            with path.open(encoding='utf-8') as f:
                rows = [json.loads(line) for line in f if line.strip()]
            if [r['epoch'] for r in rows] != list(range(1, 501)) or not all(
                    r['seed'] == seed and r['surrogate'] == 'dsh' for r in rows):
                raise ValueError(f'Unexpected DSC history: {path}')
            for layer in layers:
                values = [r['layers'][layer]['alpha'] for r in rows[-50:]]
                tail.append(dict(model=model, seed=seed, layer=layer, mean_alpha_451_500=mean(values)))
            if model != 'resnet18' and seed in REFERENCE:
                endpoints.append(dict(model=model, seed=seed,
                                      **{k: rows[-1]['layers'][k]['alpha'] for k in layers}))
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / 'boundary_means.csv', tail)
    write_csv(destination / 'reference_endpoints.csv', endpoints)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--primary', type=Path, required=True, help='Root of the primary experiments')
    parser.add_argument('--destination', type=Path, required=True)
    opts = parser.parse_args()
    extract(opts.primary, opts.destination)
