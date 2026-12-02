"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import csv


import math


import statistics


from collections import defaultdict


import torch


from dataset import task_targets


from networks.label_fusion_model import case_statistics


from networks.robust_rc_model import target_batch


def log_values(value, target):
    factor, upper = (1., 150000.) if target == 'Reff' else (1e15, 1000.)
    scaled = value.double() * factor
    assert torch.isfinite(scaled).all() and (scaled > -1).all()
    return torch.log1p(scaled) / math.log1p(upper)


@torch.no_grad()
def evaluate_log(model, loader, device, physical_scale):
    model.eval()
    chunks = {scale: {k: [] for k in ('mae', 'mse', 'rmse', 'r2')}
              for scale in ('log', 'physical')}
    present = 0
    for graph in loader:
        graph = graph.to(device)
        y, mask = task_targets(graph, model.spec)
        y = torch.where(mask, y, 0).double()
        pred = model(graph)[model.target].double()
        assert torch.isfinite(pred).all()
        batch = target_batch(graph, model.target, model.spec)
        for scale, a, b in [('log', log_values(y, model.target), log_values(pred, model.target)),
                            ('physical', y / physical_scale, pred / physical_scale)]:
            stats = case_statistics(a, b, mask, batch, graph.num_graphs)
            valid = stats['count'] > 0
            if scale == 'log':
                present += int(valid.sum())
            for key in chunks[scale]:
                select = stats['r2_valid'] if key == 'r2' else valid
                chunks[scale][key].extend(stats[key][select].cpu().tolist())
    assert present and chunks['log']['r2'] and chunks['physical']['r2']
    result = {k: statistics.fmean(v) for k, v in chunks['log'].items()}
    for key, values in chunks['physical'].items():
        power = 2 if key == 'mse' else 0 if key == 'r2' else 1
        result['physical_' + key] = statistics.fmean(values) * physical_scale ** power
    result.update(n_case=present, n_case_r2=len(chunks['log']['r2']))
    assert all(math.isfinite(v) for v in result.values())
    return result


def exported_log_metrics(path, target):
    """Independent Python float64 recalculation from physical prediction CSV."""
    grouped = defaultdict(list)
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            assert row['task'] == target and row['column'] == 'mean'
            grouped[row['case']].append(row)
    factor, upper = (1., 150000.) if target == 'Reff' else (1e15, 1000.)
    rows = []
    for case, entries in sorted(grouped.items()):
        truth = [math.log1p(float(r['true']) * factor) / math.log1p(upper) for r in entries]
        pred = [math.log1p(float(r['prediction']) * factor) / math.log1p(upper) for r in entries]
        assert all(math.isfinite(v) for v in truth + pred)
        center = statistics.fmean(truth)
        sst = math.fsum((v - center) ** 2 for v in truth)
        sse = math.fsum((a - b) ** 2 for a, b in zip(truth, pred))
        rows.append(dict(case=case, n_target=len(entries),
                         mae=statistics.fmean(abs(a-b) for a,b in zip(truth,pred)),
                         mse=sse/len(entries), rmse=math.sqrt(sse/len(entries)),
                         r2=1-sse/sst if len(entries)>=2 and sst>0 else None))
    result = {k: statistics.fmean(r[k] for r in rows if r[k] is not None)
              for k in ('mae','mse','rmse','r2')}
    result.update(n_case=len(rows), n_case_r2=sum(r['r2'] is not None for r in rows),
                  n_target=sum(r['n_target'] for r in rows))
    return result, rows
