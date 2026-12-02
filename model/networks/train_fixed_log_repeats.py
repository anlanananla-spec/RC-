"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import csv


import math


import networks.train_label_fusion as fusion


from networks.common_log_metrics import evaluate_log, exported_log_metrics


from networks.train_geometry import digest, save_json


from networks.train_robust_rc import write_csv


from networks.train_staged_rc import read_json


def worker(root, index, gpu):
    # Only validation evaluation changes. Training loss, positive outputs,
    # independent heads, pin-pin masking and physical export stay unchanged.
    fusion.evaluate = evaluate_log
    fusion.worker(root, index, gpu)
    task = read_json(root/'tasks.json')[index]
    job = root/task['directory']; run = job/'run'
    report = read_json(run/'evaluation.json')
    report['selection']['metric_scale'] = 'fixed_log; per-circuit equal weight'
    selected = report['selection']
    with (run/'history.csv').open() as stream:
        history = list(csv.DictReader(stream))
    winner = max(history, key=lambda r:(float(r['val_r2']), -float(r['val_mae'])))
    assert int(winner['epoch']) == selected['best_epoch']
    assert math.isclose(float(winner['val_r2']), selected['validation']['r2'], rel_tol=1e-12)
    metric, per_case = exported_log_metrics(run/'test_predictions.csv', task['target'])
    assert metric['n_case'] == len(read_json(run/'split.json')['test'])
    report['equal_circuit_fixed_log'] = metric
    report['selection']['test_not_used_for_selection'] = True
    save_json(run/'selection.json', report['selection'])
    save_json(run/'evaluation.json', report)
    write_csv(run/'test_per_circuit_fixed_log.csv', per_case)
    write_csv(run/'test_equal_circuit_fixed_log.csv', [metric])
    verification = read_json(job/'verified.json')
    verification.update(independent_fixed_log_metrics=True, validation_epoch_verified=True,
                        outputs_sha256={str(p.relative_to(job)):digest(p) for p in run.iterdir()
                                        if p.suffix in ('.csv','.json')})
    save_json(job/'verified.json', verification)
