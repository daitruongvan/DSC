"""Verify the published tables from processed seed and epoch records."""
import csv
import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
MODELS = ('MLP--MNIST', 'LeNet--MNIST', 'ResNet18--CIFAR-10')
METRICS = ('flip_ema', 'grad_ema', 'repeated_flip_frac')


def records(path):
    with (RESULTS / path).open(encoding='utf-8-sig', newline='') as f:
        return json.load(f) if path.endswith('.json') else list(csv.DictReader(f))


def check(row, field, value):
    if not math.isclose(float(row[field]), value, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f"{row.get('benchmark', row.get('variant'))} {field}: {row[field]} != {value}")


def holm(tests):
    adjusted = 0.0
    for i, (p, row) in enumerate(sorted(tests, key=lambda pair: pair[0])):
        adjusted = max(adjusted, min(1.0, p * (len(tests) - i)))
        yield row, adjusted


def verify_family(data, summaries, names, comparator, n):
    ablation = comparator == 'variant'
    group = 'variant' if ablation else 'benchmark'
    method = 'full_dsh' if ablation else 'dsh'
    prefix = 'full_' if ablation else ''
    rows = records(data)
    summary = records(summaries)
    if len(rows) != n * len(names) or sorted(r[group] for r in summary) != sorted(names):
        raise ValueError(f'Unexpected groups or row count: {data}')
    tests = []
    count_tests = []
    for row in summary:
        pairs = sorted((r for r in rows if r[group] == row[group]), key=lambda r: int(r['seed']))
        if [int(r['seed']) for r in pairs] != list(range(2026, 2026 + n)):
            raise ValueError(f'Invalid seed set: {data} {row[group]}')
        check(row, 'n', n)
        a = [float(r[method + '_test_accuracy']) for r in pairs]
        b = [float(r[comparator + '_test_accuracy']) for r in pairs]
        for key, values in ((method, a), (comparator, b)):
            check(row, key + '_mean', st.mean(values))
            check(row, key + '_sd', st.stdev(values))
        delta = [x - y for x, y in zip(a, b)]
        avg, sd = st.mean(delta), st.stdev(delta)
        margin = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
        check(row, 'mean_full_minus_variant' if ablation else 'mean_delta', avg)
        check(row, 'median_delta', st.median(delta))
        check(row, 'ci_low', avg - margin)
        check(row, 'ci_high', avg + margin)
        check(row, 'cohen_dz', avg / sd)
        check(row, prefix + 'wins', sum(x > 0 for x in delta))
        check(row, 'ties', delta.count(0))
        check(row, prefix + 'losses', sum(x < 0 for x in delta))
        p = stats.wilcoxon(delta, method='auto').pvalue
        check(row, 'wilcoxon_p', p)
        tests.append((p, row))
        # Also rank at the 0.01 pp resolution of a 10,000-example test set.
        counts = [round(x * 100) - round(y * 100) for x, y in zip(a, b)]
        count_p = stats.wilcoxon(counts, method='auto').pvalue
        count_tests.append((count_p, row))
        if not math.isclose(p, count_p, abs_tol=1e-12):
            print(f"{data} {row[group]}: raw p = {p:.8g}, integer-count p = {count_p:.8g}")
    for row, adjusted in holm(tests):
        check(row, 'wilcoxon_holm_p', adjusted)
    for row, adjusted in holm(count_tests):
        check(row, 'wilcoxon_holm_p', adjusted)
    print(f'Verified {len(rows)} pairs: {data}', flush=True)


def verify_diagnostics():
    data = records('main/diagnostics_per_seed.csv')
    summary = records('main/tail_layer_statistics.csv')
    if len(data) != 120:
        raise ValueError('Expected 120 primary runs')
    tests = []
    for model in MODELS:
        layer = 'fc' if model.startswith('ResNet') else 'fc2'
        by_method = {}
        for method in ('ste', 'dsh'):
            rows = [r for r in data if (r['benchmark'], r['layer'], r['method']) == (model, layer, method)]
            if [int(r['seed']) for r in rows] != list(range(2026, 2046)):
                raise ValueError(f'Invalid diagnostics: {model} {method}')
            by_method[method] = rows
        for metric in METRICS:
            row, = [r for r in summary if (r['benchmark'], r['layer'], r['metric']) == (model, layer, metric)]
            a = [float(r[metric]) for r in by_method['dsh']]
            b = [float(r[metric]) for r in by_method['ste']]
            check(row, 'ste_mean', st.mean(b))
            check(row, 'dsh_mean', st.mean(a))
            p = stats.wilcoxon(a, b, method='auto').pvalue
            check(row, 'wilcoxon_p', p)
            tests.append((p, row))
    reported = {
        ('ResNet18--CIFAR-10', 'flip_ema'): '0.0008',
        ('ResNet18--CIFAR-10', 'grad_ema'): '0.0042',
        ('ResNet18--CIFAR-10', 'repeated_flip_frac'): '0.0003',
    }
    for row, adjusted in holm(tests):
        key = row['benchmark'], row['metric']
        display = '<0.0001' if adjusted < 0.0001 else f'{adjusted:.4f}'
        if display != reported.get(key, '<0.0001'):
            raise ValueError(f'Table 5 mismatch for {key}: {display}')
        print(*key, f'Holm p = {adjusted:.8g}', flush=True)


if __name__ == '__main__':
    verify_family('main/paired_test_accuracy_detailed.csv', 'main/primary_statistics.json', MODELS, 'ste', 20)
    verify_family('reste/reste_per_seed.csv', 'reste/reste_primary_statistics.csv', MODELS, 'reste', 10)
    verify_family('standard_lr/standard_lr_per_seed.csv', 'standard_lr/standard_lr_primary_statistics.csv',
                  MODELS[:2], 'ste', 10)
    verify_family('ablation/ablation_per_seed.csv', 'ablation/ablation_statistics.csv',
                  ('flip_only', 'grad_only', 'additive_score', 'no_ema', 'no_reference',
                   'ema_reference', 'fixed_alpha'), 'variant', 5)
    verify_diagnostics()
    subprocess.run([sys.executable, str(ROOT / 'controls/analyze.py'), '--check'], check=True)
