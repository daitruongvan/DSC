import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'controls'
OUTPUTS = ROOT / 'outputs' / 'controls'
SEEDS = range(2026, 2036)
REFERENCE = range(2036, 2046)
WORKERS = {'mlp': 2, 'lenet': 4, 'resnet18': 8}
MODELS = ('mlp', 'lenet')
ALPHAS = (0.1, 0.2, 0.3, 0.5)
SETTINGS = {'eta_0p001': (0.001, 0.03), 'eta_0p004': (0.004, 0.03),
            'alpha_init_0p01': (0.002, 0.01), 'alpha_init_0p1': (0.002, 0.1)}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def linear_boundary(update, epochs=500):
    if not 0 <= update <= epochs:
        raise ValueError('Boundary update index outside schedule.')
    return 0.03 + 0.97 * update / epochs


def matched_schedule(model, epochs=500):
    rows = [r for r in read_csv(RESULTS / 'reference_endpoints.csv') if r['model'] == model]
    if [int(r['seed']) for r in rows] != list(REFERENCE):
        raise ValueError('Expected exactly one endpoint per reference seed in seed order')
    end = {k: math.fsum(float(r[k]) for r in rows) / len(rows) for k in ('fc1', 'fc2')}
    return dict(model=model, donor_seeds=list(REFERENCE), evaluation_seeds=list(SEEDS),
                rule='Linear interpolation from original initial boundary to frozen donor mean epoch-500 boundary, separately per target layer. No outcome-based tuning.',
                boundaries=[{k: 0.03 + (v - 0.03) * i / epochs for k, v in end.items()}
                            for i in range(epochs + 1)])


def accuracy_specs():
    for model in MODELS:
        yield model, 'matched', 'linear_matched', 0.002, 0.03
        yield model, 'linear', 'linear_0p03_to_1', 0., 0.03
        for alpha in ALPHAS:
            yield model, 'fixed', 'alpha_' + str(alpha).replace('.', 'p'), 0., alpha
    for name, (eta, alpha) in SETTINGS.items():
        yield 'lenet', 'sensitivity', name, eta, alpha


def timing_specs():
    for model in WORKERS:
        for repeat in (1, 2, 3):
            for method in (('dsc', 'ste') if repeat == 2 else ('ste', 'dsc')):
                yield model, repeat, method
