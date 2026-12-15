#!/usr/bin/env python3
"""Exact trailing MA1000 on the logged per-step TensorBoard lm loss (CPU)."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/training/revision_20261212'
LABELS = ('baseline', 'FP8', 'INT8', 'NVFP4', 'NVFP4-SR')


def load_series(path, step):
    with Path(path).open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or set(rows[0]) != {'step', *LABELS}:
        raise ValueError(f'Invalid columns: {path}')
    if [int(r['step']) for r in rows] != list(range(step, 30001, step)):
        raise ValueError(f'Invalid step coverage: {path}')
    data = {k: [float(r[k]) for r in rows] for k in LABELS}
    if not all(math.isfinite(v) for series in data.values() for v in series):
        raise ValueError(f'Nonfinite loss: {path}')
    return data


def moving_average(values, width=1000):
    # The source is binary32; fsum computes each window independently.
    return [math.fsum(values[i-width:i])/width for i in range(width, len(values)+1)]


def calculate(data):
    ma = {k: moving_average(data[k]) for k in LABELS}
    target = ma['NVFP4'][-1]
    result = []
    for k in LABELS:
        v = ma[k]
        first = next((i+1000 for i, x in enumerate(v) if x <= target), None)
        last_above = max((i+1000 for i, x in enumerate(v) if x > target), default=999)
        sustained = last_above+1 if last_above < 30000 else None
        result.append((k, first, sustained))
    return target, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=DATA/'training_loss_step1.csv')
    p.add_argument('--output', type=Path, default=ROOT/'results/tables/step5_ma1000_threshold.csv')
    a = p.parse_args()
    target, result = calculate(load_series(a.input, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['target_from_nvfp4_step30000', repr(target)])
        w.writerow([])
        w.writerow(['run', 'first_step_ma1000_le_target', 'first_step_after_which_ma1000_never_exceeds_target'])
        w.writerows(result)
    print('target:', repr(target))
    for row in result:
        print(*row)

if __name__ == '__main__':
    main()
