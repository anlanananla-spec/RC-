"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import logging


import os


from pathlib import Path


import statistics


import time


import numpy as np


import torch


from torch import nn


from torch_geometric.loader import DataLoader


from networks.common_log_metrics import exported_log_metrics


from networks.direct_training_metrics import evaluate_log, training_loss


from dataset import RC, NODE_TYPES, PIN_RES, PORT_RES, read_graph


from networks.direct_topology_rc import DirectTopologyRC, assert_input_schema


from networks.label_fusion_model import variance_floor


from loss import TargetScaler


from networks.mean_rc_model import SelectedLogTransform, project_graphs


from networks.pinpin_rc_model import pinpin_graphs


from networks.train_cg import strict_verify


from networks.train_geometry import digest, save_json, test_cases


from networks.train_robust_rc import write_csv


from networks.train_staged_rc import read_json, seed_all, cpu_state, heartbeat, check_split, reff_diagnostics


def load_graphs(root, ids, target):
    manifest = read_json(root / 'manifest.json')
    graphs = {}
    audit = []
    for case in ids:
        entry = manifest[case]
        path = Path(entry['path'])
        assert digest(path) == entry['sha256']
        graph = read_graph(path, targets={target: RC[target]})
        if target == 'Reff':
            audit.append(dict(case=case,
                              kept_pin_pin_mean=int(graph[PIN_RES].edge_label_mask[:, 0].sum()),
                              excluded_port_pin_mean=int(graph[PORT_RES].edge_label_mask[:, 0].sum())))
        graphs[case] = graph
    if target == 'Reff':
        graphs = pinpin_graphs(graphs)
    graphs = project_graphs(graphs, target, 1)
    for graph in graphs.values():
        assert_input_schema(graph, target)
    return graphs, audit


def worker(root, index, gpu):
    torch.set_num_threads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(gpu) and torch.cuda.is_available()
    task = read_json(root / 'tasks.json')[index]
    protocol = read_json(root / 'protocol.json')
    job = root / task['directory']; job.mkdir(parents=True, exist_ok=True)
    run = job / 'run'; run.mkdir(exist_ok=False)
    target, family, seed = task['target'], task['family'], task['seed']
    heartbeat(job, 'loading_train_val', gpu=gpu)
    split = read_json(root / 'splits' / f'{target}_{family}.json')
    check_split(split, family, read_json(root / 'manifest.json'))
    if protocol['smoke']:
        split = {s: ids[:2] for s, ids in split.items()}
    save_json(run / 'split.json', split)
    # Do not load held-out test tensors until the selected checkpoint is fixed.
    graphs, scope = load_graphs(root, split['train'] + split['val'], target)
    train_graphs = [graphs[c] for c in split['train']]
    dims = {n: train_graphs[0][n].x.shape[1] for n in NODE_TYPES}
    transform = SelectedLogTransform.fit(train_graphs, target, 1)
    seed_all(seed); np.random.seed(seed)
    model = DirectTopologyRC(target, dims, transform, train_graphs)
    scaler = TargetScaler.fit(train_graphs, {target: model.spec})
    physical_scale = float(scaler.stats[target][1][0])
    floor = variance_floor(train_graphs, model.spec, physical_scale)
    config = dict(task, input_dims=dims, architecture='context_jk direct end-to-end',
                  pretrained_checkpoint=None, physical_labels_used=False,
                  physical_prediction_head=False, physical_auxiliary_loss=False,
                  normalization_fit_cases=split['train'], reff_scope='pin_pin',
                  loss_kind='log_relative_mse_1', physical_scale=physical_scale,
                  relative_variance_floor=floor,
                  parameters=sum(p.numel() for p in model.parameters()),
                  comparison='Historical frozen-geometry system, not single-factor ablation')
    save_json(run / 'model_config.json', config)
    save_json(run / 'transform.json', {k: v.tolist() for k, v in transform.state_dict().items()})
    save_json(run / 'input_normalizer.json', {k: v.tolist() for k, v in model.backbone.normalizer.state_dict().items()})
    logger = logging.getLogger(str(run)); logger.setLevel(logging.INFO); logger.propagate = False
    handler = logging.FileHandler(run / 'train.log')
    handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s')); logger.addHandler(handler)
    logger.info('%s %s seed%d | no physical labels, no pretraining | GPU%d', target, family, seed, gpu)
    logger.info('train=%d val=%d test=%d | validation fixed-log R2 selection', *(len(split[s]) for s in ('train','val','test')))
    device = torch.device('cuda:0'); model.to(device)
    loaders = {s: DataLoader([graphs[c] for c in split[s]], batch_size=32,
                            shuffle=s == 'train', num_workers=0,
                            generator=torch.Generator().manual_seed(seed + 2718)) for s in ('train', 'val')}
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 40, gamma=.5)
    seed_all(seed); np.random.seed(seed)
    best = None; best_epoch = -1; history = []; started = time.time()
    for epoch in range(protocol['epochs']):
        model.train(); losses = []
        for graph in loaders['train']:
            graph = graph.to(device); optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, graph, 'log_relative_mse_1', physical_scale, floor)
            assert torch.isfinite(loss)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step(); losses.append(loss.item())
        val = evaluate_log(model, loaders['val'], device, physical_scale)
        history.append(dict(epoch=epoch, train_loss=statistics.mean(losses), **{'val_'+k:v for k,v in val.items()}))
        if best is None or (val['r2'], -val['mae']) > (best['r2'], -best['mae']):
            best, best_epoch = val, epoch
            torch.save(dict(model=cpu_state(model), config=config, scaler=scaler.stats,
                            epoch=epoch, validation=val, split=split), run / 'best_rc.pt')
        scheduler.step()
        write_csv(run / 'history.csv', history)
        logger.info('Epoch %d | loss %.7g | val R2 %.8g MAE %.8g', epoch, statistics.mean(losses), val['r2'], val['mae'])
        heartbeat(job, 'training', gpu=gpu, epoch=epoch+1, epochs=protocol['epochs'], best_val_r2=best['r2'])
    selected = dict(best_epoch=best_epoch, validation=best, test_not_used_for_selection=True,
                    rule='validation equal-circuit fixed-log R2; MAE tie break')
    save_json(run / 'selection.json', selected)
    model.load_state_dict(torch.load(run / 'best_rc.pt', map_location='cpu', weights_only=False)['model'])
    heartbeat(job, 'loading_test_after_selection', gpu=gpu)
    test_graphs, test_scope = load_graphs(root, split['test'], target)
    graphs.update(test_graphs)
    report = test_cases(model, split['test'], graphs, scaler.to(device), device, run,
                        logger, specs={target: model.spec}, physical_predictions=True, per_column_log=True)
    independent = strict_verify(run, target)
    metric, per_case = exported_log_metrics(run / 'test_predictions.csv', target)
    assert metric['n_case'] == len(split['test'])
    winner = max(history, key=lambda r: (r['val_r2'], -r['val_mae']))
    assert winner['epoch'] == best_epoch
    write_csv(run / 'test_per_circuit_fixed_log.csv', per_case)
    write_csv(run / 'test_equal_circuit_fixed_log.csv', [metric])
    if target == 'Reff':
        write_csv(run / 'target_scope_audit.csv', scope + test_scope)
        assert metric['n_target'] == sum(r['kept_pin_pin_mean'] for r in test_scope)
        reff_diagnostics(run, graphs, split)
    report.update(selection=selected, equal_circuit_fixed_log=metric,
                  seconds=time.time()-started, config=config)
    save_json(run / 'evaluation.json', report)
    save_json(job / 'verified.json', dict(independent, no_geometry_schema_verified=True,
              validation_epoch_verified=True,
              outputs_sha256={str(p.relative_to(job)):digest(p) for p in run.iterdir() if p.suffix in ('.csv','.json')}))
    save_json(job / 'status.json', dict(stage='complete', gpu=gpu, pid=os.getpid(), updated_at=time.time()))
    logger.removeHandler(handler); handler.close()
