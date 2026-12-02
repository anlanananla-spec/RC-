"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import json


import math


def strict_verify(run, target='Cg'):
    """Independent NumPy recomputation, with tolerances suitable for F and F^4."""
    from networks.verify_geometry_run import calculate, read_csv
    groups, pooled = {}, {}
    for r in read_csv(run/'test_predictions.csv'):
        assert r['task'] == target
        assert all(math.isfinite(float(r[k])) for k in ('true', 'prediction'))
        groups.setdefault((r['case'], r['column']), []).append(r)
        pooled.setdefault(r['column'], []).append(r)
    split = json.loads((run/'split.json').read_text())
    assert {k[0] for k in groups} == set(split['test'])
    calculated = {k: calculate(v) for k, v in groups.items()}

    def compare(row, expected):
        for key in ('mae', 'mse', 'rmse', 'r2'):
            a, b = float(row[key]), float(expected[key])
            if math.isnan(a) and math.isnan(b):
                continue
            assert math.isclose(a, b, rel_tol=1e-7,
                                abs_tol=1e-8 if key == 'r2' else 1e-300), (key, a, b)

    for r in read_csv(run/'test_per_circuit_physical.csv'):
        key = (r['case'], r['column'])
        assert int(r['n_target']) == len(groups[key])
        compare(r, calculated[key])
    for r in read_csv(run/'test_pooled_physical.csv'):
        assert int(r['n_target']) == len(pooled[r['column']])
        compare(r, calculate(pooled[r['column']]))
    for r in read_csv(run/'test_equal_circuit_physical.csv'):
        expected = {}
        for metric in ('mae', 'mse', 'rmse', 'r2'):
            vals = [v[metric] for k, v in calculated.items()
                    if k[1] == r['column'] and math.isfinite(v[metric])]
            assert len(vals) == int(r['n_case_'+metric])
            expected[metric] = sum(vals)/len(vals) if vals else float('nan')
        compare(r, expected)
    return {'independent_numpy_metrics': True, 'test_cases': len(split['test']),
            'tiny_unit_relative_tolerance': 1e-7}
