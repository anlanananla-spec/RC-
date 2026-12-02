"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import json


import math


import os


import random


import time


import numpy as np


import torch


from dataset import RC, RESISTANCE_RELATIONS, task_targets


from networks.analyze_rc_bottlenecks import read_csv, grouped_metrics, quantile_bin, relation_name


from networks.train_geometry import save_json


from networks.train_robust_rc import write_csv


def read_json(path):
    return json.loads(path.read_text())


def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def check_split(split, outer, universe):
    flat = sum(split.values(), [])
    assert len(flat) == len(set(flat)) and set(flat) <= set(universe)
    assert all(c.split('/')[0] != outer for s in ('train', 'val') for c in split[s])
    assert all(c.split('/')[0] == outer for c in split['test'])
    assert split['train']


def heartbeat(job, phase, **kw):
    save_json(job/'status.json', dict(stage='running', phase=phase, pid=os.getpid(),
                                    updated_at=time.time(), **kw))


def reff_diagnostics(run, graphs, split):
    """Reproduce main metrics and report body/tail/type errors using train thresholds."""
    thresholds={}; threshold_rows=[]
    relation_labels=('all','pin_pin','port_pin') if any(graphs[c][RESISTANCE_RELATIONS[1]].edge_label_mask[:,0].any() for c in split['train']) else ('all','pin_pin')
    for label in relation_labels:
        relations=RESISTANCE_RELATIONS if label=='all' else (RESISTANCE_RELATIONS[0 if label=='pin_pin' else 1],)
        values=[]
        for c in split['train']:
            for relation in relations:
                store=graphs[c][relation]
                values.extend(store.edge_label[:,0][store.edge_label_mask[:,0]].double().tolist())
        assert values
        thresholds[label]=np.quantile(values,[.5,.9,.99])
        threshold_rows.append(dict(relation=label,n_train_targets=len(values),
                                   q50=thresholds[label][0],q90=thresholds[label][1],q99=thresholds[label][2]))
    exported=read_csv(run/'test_predictions.csv'); expected=set(); seen=set()
    for c in split['test']:
        _,mask=task_targets(graphs[c],RC['Reff'])
        expected.update((c,i) for i in mask[:,0].nonzero().flatten().tolist())
    for row in exported:
        assert row['column']=='mean'
        c=row['case']; i=int(row['target_index']); g=graphs[c]
        assert (c,i) in expected and (c,i) not in seen
        seen.add((c,i))
        n,m=(g[r].edge_index.size(1) for r in RESISTANCE_RELATIONS)
        row['relation']=relation_name(i,n,m)
        relation=RESISTANCE_RELATIONS[0 if i<n else 1]
        assert float(row['true'])==float(g[relation].edge_label[i if i<n else i-n,0])
    assert seen==expected
    overall=grouped_metrics(exported); groups=[]
    primary=read_csv(run/'test_equal_circuit_physical.csv')[0]
    for key in ('mae','mse','rmse','r2'):
        a,b=overall['equal_case_'+key],float(primary[key])
        assert (math.isnan(a) and math.isnan(b)) or math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-8)
    for label in relation_labels:
        subset=exported if label=='all' else [r for r in exported if r['relation']==label]
        bins={'all':subset}
        for name in ('train_q00_50','train_q50_90','train_q90_99','above_train_q99'):
            bins[name]=[r for r in subset if quantile_bin(float(r['true']),thresholds[label])==name]
        for name,rows in bins.items():
            stats=grouped_metrics(rows)
            stats['pooled_sae_share']=stats['pooled_sae']/overall['pooled_sae'] if overall['pooled_sae'] else 0.
            stats['pooled_sse_share']=stats['pooled_sse']/overall['pooled_sse'] if overall['pooled_sse'] else 0.
            groups.append(dict(relation=label,range=name,**stats))
    write_csv(run/'reff_group_metrics.csv',groups)
    write_csv(run/'reff_train_thresholds.csv',threshold_rows)
