"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

from collections import defaultdict


import csv


import math


from pathlib import Path


import numpy as np


def read_csv(path):
    with Path(path).open() as f: return list(csv.DictReader(f))


def metrics(rows):
    if not rows: return dict(mae=float('nan'),mse=float('nan'),rmse=float('nan'),r2=float('nan'))
    y=np.array([float(r['true']) for r in rows]); p=np.array([float(r['prediction']) for r in rows])
    error=p-y; mse=float(np.mean(error**2)); sst=float(np.sum((y-y.mean())**2))
    return {'mae':float(np.mean(np.abs(error))),'mse':mse,'rmse':math.sqrt(mse),
            'r2':float(1-np.sum(error**2)/sst) if len(y)>1 and sst>0 else float('nan')}


def grouped_metrics(rows):
    grouped=defaultdict(list)
    for row in rows: grouped[row['case']].append(row)
    percase=[metrics(rr) for rr in grouped.values()]
    out={'n_case':len(grouped),'n_target':len(rows)}
    for key in ('mae','mse','rmse','r2'):
        valid=[r[key] for r in percase if math.isfinite(r[key])]
        out['equal_case_'+key]=float(np.mean(valid)) if valid else float('nan')
        out['n_case_'+key]=len(valid)
    out.update({'pooled_'+k:v for k,v in metrics(rows).items()})
    errors=np.array([float(r['prediction'])-float(r['true']) for r in rows])
    out.update(pooled_sae=float(np.abs(errors).sum()),pooled_sse=float((errors**2).sum()),
               pooled_bias=float(errors.mean()) if len(errors) else float('nan'))
    return out


def quantile_bin(y,thresholds):
    # Equality belongs to the lower bin; thresholds are fitted on training ONLY.
    return ('train_q00_50','train_q50_90','train_q90_99','above_train_q99')[int(np.searchsorted(thresholds,y,side='left'))]


def relation_name(index,n_pin,n_port):
    assert 0<=index<n_pin+n_port
    return 'pin_pin' if index<n_pin else 'port_pin'
