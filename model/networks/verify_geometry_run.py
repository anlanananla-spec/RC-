"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import csv


import json


import math


import numpy as np


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def calculate(rows):
    y = np.array([float(r['true']) for r in rows])
    p = np.array([float(r['prediction']) for r in rows])
    error = p-y
    mse = np.mean(error**2)
    sst = np.sum((y-y.mean())**2)
    return {'mae': np.mean(abs(error)), 'mse': mse, 'rmse': np.sqrt(mse),
            'r2': 1-np.sum(error**2)/sst if len(y)>1 and sst>0 else float('nan')}


def compare(actual, expected):
    for metric in ('mae','mse','rmse','r2'):
        a,b = float(actual[metric]), float(expected[metric])
        if math.isnan(a) and math.isnan(b):
            continue
        if not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10):
            raise AssertionError((metric,a,b))


def verify(root, expected_cases=None):
    total_cases = 0
    for run in sorted(root.glob('test_*/runs/baseline_seed*')):
        split = json.loads((run/'split.json').read_text())
        heldout = run.parents[1].name.removeprefix('test_')
        assert len(set(sum(split.values(),[]))) == sum(map(len,split.values()))
        assert all(c.split('/')[0] == heldout for c in split['test'])
        assert all(c.split('/')[0] != heldout for s in ('train','val') for c in split[s])
        groups, pooled = {}, {}
        for row in read_csv(run/'test_predictions.csv'):
            key = (row['case'],row['task'],row['column'])
            groups.setdefault(key,[]).append(row)
            pooled.setdefault(key[1:],[]).append(row)
        calculated = {k: calculate(v) for k,v in groups.items()}
        for row in read_csv(run/'test_per_circuit_physical.csv'):
            key = (row['case'],row['task'],row['column'])
            assert len(groups[key]) == int(row['n_target'])
            compare(row, calculated[key])
        for row in read_csv(run/'test_pooled_physical.csv'):
            key = (row['task'],row['column'])
            assert len(pooled[key]) == int(row['n_target'])
            compare(row, calculate(pooled[key]))
        for row in read_csv(run/'test_equal_circuit_physical.csv'):
            case_metrics = [v for k,v in calculated.items() if k[1:] == (row['task'],row['column'])]
            equal = {}
            for m in ('mae','mse','rmse','r2'):
                valid = [v[m] for v in case_metrics if math.isfinite(v[m])]
                assert len(valid) == int(row['n_case_'+m])
                equal[m] = np.mean(valid) if valid else float('nan')
            compare(row,equal)
        total_cases += len(split['test'])
        print('PASS', heldout, len(split['test']), 'test circuits', flush=True)
    if expected_cases is None:
        expected_cases = sum(json.loads((root/'protocol.json').read_text())['family_counts'].values())
    assert total_cases == expected_cases
    print('PASS all per-circuit, pooled and equal-circuit physical metrics; cases=',total_cases)
