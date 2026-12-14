"""Rebuild the paired accuracy and training cost summaries without PyTorch."""
import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import rankdata, t

from protocol import (ROOT, RESULTS, SEEDS, WORKERS, accuracy_specs, matched_schedule,
                      read_csv, timing_specs, write_csv)


def check_boundaries():
    rows = index(read_csv(RESULTS / 'boundary_means.csv'), ('model', 'layer', 'seed'))
    for model, layer, expected in [('mlp', 'fc1', '0.2646'), ('mlp', 'fc2', '0.2083'),
                                   ('lenet', 'fc1', '0.4180'), ('lenet', 'fc2', '0.3209'),
                                   ('resnet18', 'fc', '0.0779')]:
        avg = mean(float(rows.pop((model, layer, str(s)))['mean_alpha_451_500'])
                   for s in range(2026, 2046))
        if f'{avg:.4f}' != expected:
            raise ValueError(f'Boundary mismatch: {model} {layer}')
    if rows:
        raise ValueError('Unexpected boundary observations')
    for model, digest in [('mlp', 'c81265a40bc049d41572b821ce4d45d18b0802077794c245f7263c4bbfeb4b77'),
                          ('lenet', 'c7121c137089405913b24a26d147dcb4417392e4f62793a0d0bd90a9efb01473')]:
        schedule = json.dumps(matched_schedule(model), indent=2) + '\n'
        if hashlib.sha256(schedule.encode()).hexdigest() != digest:
            raise ValueError(f'Schedule differs from the recorded run: {model}')


def signed_rank(deltas):
    nonzero = [x for x in deltas if x]
    ranks = rankdata([abs(x) for x in nonzero])
    observed = abs(sum(rank if x > 0 else -rank for rank, x in zip(ranks, nonzero)))
    outcomes = itertools.product((-1, 1), repeat=len(ranks))
    extreme = sum(abs(sum(r * s for r, s in zip(ranks, signs))) >= observed for signs in outcomes)
    return extreme / 2**len(ranks)


def index(records, fields):
    result = {}
    for row in records:
        key = tuple(row[k] for k in fields)
        if key in result:
            raise ValueError(f'Duplicate observation: {key}')
        result[key] = row
    return result


def accuracy_tables(folder):
    baseline = index(read_csv(ROOT / 'results/main/paired_test_accuracy_detailed.csv'),
                     ('benchmark', 'seed'))
    records = index(read_csv(folder / 'accuracy.csv'), ('model', 'family', 'variant', 'seed'))
    results = []
    families = defaultdict(list)
    for model, family, variant, _, _ in accuracy_specs():
        benchmark = {'mlp': 'MLP--MNIST', 'lenet': 'LeNet--MNIST'}[model]
        dsc, other = [], []
        for seed in SEEDS:
            key = (model, family, variant, str(seed))
            row = records.pop(key)
            score = float(row['accuracy'])
            ref = float(baseline[benchmark, str(seed)]['dsh_test_accuracy'])
            if not (1 <= int(row['selected_epoch']) <= 500 and 0 <= score <= 100 and 0 <= ref <= 100):
                raise ValueError(f'Invalid accuracy or checkpoint: {key}')
            dsc.append(ref)
            other.append(score)
        direction = 1 if family != 'sensitivity' else -1
        delta = [round(direction * (x - y), 10) for x, y in zip(dsc, other)]
        n = len(delta)
        margin = t.ppf(.975, n - 1) * stdev(delta) / math.sqrt(n)
        avg = mean(delta)
        result = dict(table={'fixed': 7, 'sensitivity': 8}.get(family, 6), model=model,
                      family=family, variant=variant, n=n, dsc_mean=f'{mean(dsc):.3f}',
                      variant_mean=f'{mean(other):.3f}',
                      direction='DSC-variant' if direction == 1 else 'variant-DSC',
                      delta_pp=f'{avg:+.4f}', ci_low_pp=f'{avg-margin:.4f}', ci_high_pp=f'{avg+margin:.4f}',
                      exact_p=signed_rank(delta))
        results.append(result)
        families[family].append(result)
    if records:
        raise ValueError(f'Unexpected accuracy rows: {list(records)[:3]}')
    for rows in families.values():
        adjusted = 0.
        for i, row in enumerate(sorted(rows, key=lambda r: r['exact_p'])):
            adjusted = max(adjusted, min(1., row['exact_p'] * (len(rows) - i)))
            row['holm_p'] = f'{adjusted:.4f}'
    return sorted(results, key=lambda r: r['table'])


def cost_table(folder):
    records = index(read_csv(folder / 'timing.csv'), ('model', 'repeat', 'method', 'epoch'))
    gpu, runs = {}, {}
    for model, repeat, method in timing_specs():
        seconds, memory = [], []
        for epoch in range(2, 22):
            key = (model, str(repeat), method, str(epoch))
            row = records.pop(key)
            if row['seed'] != '2026' or gpu.setdefault(model, row['gpu']) != row['gpu']:
                raise ValueError(f'Mixed GPU or seed: {key}')
            sec, peak = float(row['seconds']), int(row['peak_allocated_bytes'])
            if not math.isfinite(sec) or sec <= 0 or peak <= 0:
                raise ValueError(f'Invalid time or memory: {key}')
            seconds.append(sec)
            memory.append(peak)
        runs[model, repeat, method] = mean(seconds), max(memory)
    if records:
        raise ValueError('Unexpected timing observations')
    results = []
    for model in WORKERS:
        times, memory = [], []
        for repeat in (1, 2, 3):
            ste_s, ste_mem = runs[model, repeat, 'ste']
            dsc_s, dsc_mem = runs[model, repeat, 'dsc']
            times.append(100 * (dsc_s / ste_s - 1))
            memory.append((dsc_mem - ste_mem) / 2**20)
        results.append(dict(model=model, gpu=gpu[model], repeats=3,
                            time_increase_pct=f'{mean(times):.2f}', extra_peak_MiB=f'{mean(memory):.3f}'))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=RESULTS)
    parser.add_argument('--save', type=Path, help='Write summaries to a new directory')
    parser.add_argument('--check', action='store_true', help='Compare with the published summaries')
    args = parser.parse_args()
    if args.check:
        check_boundaries()
    tables = {'accuracy_summary.csv': accuracy_tables(args.input),
              'timing_summary.csv': cost_table(args.input)}
    if args.save:
        args.save.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        print(','.join(rows[0]))
        for row in rows:
            print(','.join(map(str, row.values())))
        if args.check:
            computed = [{k: str(v) for k, v in row.items()} for row in rows]
            if computed != read_csv(RESULTS / name):
                raise SystemExit('Mismatch: ' + name)
        if args.save:
            write_csv(args.save / name, rows)
    if args.check:
        print('Verified all 16 paired comparisons and 3 cost summaries.')


if __name__ == '__main__':
    main()
