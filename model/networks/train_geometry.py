"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import csv


import hashlib


import json


import logging


import math


import os


import random


import sys


import time


import torch


from torch_geometric.loader import DataLoader


from dataset import NODE_GEOMETRY as GEOMETRY, task_targets


from networks.geometry_model import GeometryModel, MODEL_VARIANT


from loss import TargetScaler, loss_for_batch


from networks.metrics import TaskMetrics, finite_average


FAMILIES = ('five_transistors_ota', 'ahuja_ota', 'miller_ota', 'ota_ff', 'ota_lpf')


METRICS = ('mae', 'mse', 'rmse', 'r2')


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def save_json(path, value):
    if path.name == 'status.json':
        value = dict(value, updated_at=time.time())
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_split(cases, heldout, seed):
    split = {'train': [], 'val': [], 'test': []}
    for family in FAMILIES:
        ids = sorted(c for c in cases if c.split('/')[0] == family)
        if len(ids) < 2:
            raise ValueError(f'Insufficient circuits for {family}')
        if family == heldout:
            split['test'] = ids
        else:
            random.Random(f'{seed}:{family}').shuffle(ids)
            n_val = max(1, round(len(ids) * 0.1))
            split['val'].extend(ids[:n_val])
            split['train'].extend(ids[n_val:])
    assert sum(map(len, split.values())) == len(cases)
    assert len(set(sum(split.values(), []))) == len(cases)
    assert all(c.split('/')[0] != heldout for s in ('train', 'val') for c in split[s])
    return split


def new_metrics(device, specs=GEOMETRY):
    return {task: TaskMetrics(len(spec[3]), device) for task, spec in specs.items()}


def macro(acc, scaler, specs=GEOMETRY):
    tasks = [acc[t].summarize(scaler.stats[t][1])[0] for t in specs]
    return {m: finite_average([r[m] for r in tasks]) for m in METRICS}


@torch.no_grad()
def evaluate(model, loader, scaler, device, specs=GEOMETRY):
    model.eval()
    acc = new_metrics(device, specs)
    for graph in loader:
        graph = graph.to(device)
        pred = model(graph)
        for task, spec in specs.items():
            if not torch.isfinite(pred[task]).all():
                raise RuntimeError('Non-finite geometry prediction')
            y, mask = task_targets(graph, spec)
            acc[task].update(pred[task], scaler.target(task, y, mask), mask, 'mse')
    return macro(acc, scaler, specs)


@torch.no_grad()
def test_cases(model, ids, graphs, scaler, device, run, logger, specs=GEOMETRY,
               physical_predictions=False, per_column_log=False):
    model.eval()
    pooled = new_metrics('cpu', specs)
    rows, norm_rows, predictions = [], [], []
    for case in ids:
        graph = graphs[case].clone().to(device)
        pred = model(graph)
        normalized = new_metrics('cpu', specs)
        for task, spec in specs.items():
            y, mask = task_targets(graph, spec)
            mean, scale = scaler.stats[task]
            if physical_predictions:
                physical = pred[task].double().cpu()
                standardized = scaler.target(task, pred[task].double(), mask)
            else:
                physical = (pred[task].double() * scale + mean).cpu()
                standardized = pred[task]
            target = y.cpu()
            valid = mask.cpu()
            normalized[task].update(standardized.cpu(), scaler.target(task, y, mask).cpu(), valid, 'mse')
            case_acc = TaskMetrics(len(spec[3]), 'cpu')
            case_acc.update(physical, target, valid, 'mse')
            pooled[task].merge(case_acc)
            metrics = case_acc.summarize(torch.ones(len(spec[3])))[1]
            for j, column in enumerate(spec[3]):
                if per_column_log:
                    logger.info('Test %s | %s %s | N=%d MAE=%.8g MSE=%.8g RMSE=%.8g R2=%.8g (original units)',
                                case, task, column, metrics['n'][j], *(metrics[m][j] for m in METRICS))
                rows.append({'case': case, 'task': task, 'column': column,
                             'n_target': metrics['n'][j], **{m: metrics[m][j] for m in METRICS}})
                for i in valid[:, j].nonzero().flatten().tolist():
                    predictions.append({'case': case, 'task': task, 'column': column,
                                        'target_index': i, 'true': target[i, j].item(),
                                        'prediction': physical[i, j].item()})
        summary = macro(normalized, scaler.to('cpu'), specs)
        norm_rows.append({'case': case, **summary})
        if not per_column_log:
            logger.info('Test %s | normalized MAE=%.6g MSE=%.6g RMSE=%.6g R2=%.6g',
                        case, *(summary[m] for m in METRICS))
    equal, pooled_rows = [], []
    for task, spec in specs.items():
        physical = pooled[task].summarize(torch.ones(len(spec[3])))[1]
        for j, column in enumerate(spec[3]):
            selected = [r for r in rows if r['task'] == task and r['column'] == column]
            result = {'task': task, 'column': column, 'n_target': sum(r['n_target'] for r in selected)}
            for metric in METRICS:
                values = [r[metric] for r in selected if math.isfinite(r[metric])]
                result[metric] = finite_average(values)
                result[f'n_case_{metric}'] = len(values)
            equal.append(result)
            pooled_rows.append({'task': task, 'column': column, 'n_target': physical['n'][j],
                                **{m: physical[m][j] for m in METRICS}})
    for name, data in [('test_per_circuit_physical', rows), ('test_per_circuit', norm_rows),
                       ('test_equal_circuit_physical', equal), ('test_pooled_physical', pooled_rows),
                       ('test_predictions', predictions)]:
        save_csv(run / f'{name}.csv', data)
    logger.info('测试集：逐电路等权平均（原单位；常数列 R2 未定义，报告有效电路数）')
    for r in equal:
        logger.info('%-24s MAE=%.8g RMSE=%.8g R2=%.8g N_case_R2=%d',
                    r['column'], r['mae'], r['rmse'], r['r2'], r['n_case_r2'])
    return {'equal_circuit_physical': equal, 'pooled_physical': pooled_rows,
            'equal_circuit_normalized': {m: finite_average([r[m] for r in norm_rows]) for m in METRICS}}


def run_fold(family, graphs, args, root, dims, status_path=None,
             model_factory=None, split_override=None, metadata=None):
    run = root / f'test_{family}' / 'runs' / f'baseline_seed{args.seed}'
    run.mkdir(parents=True, exist_ok=False)
    split = split_override if split_override is not None else make_split(graphs, family, args.seed)
    assert set(split) == {'train', 'val', 'test'}
    assert len(set(sum(split.values(), []))) == sum(map(len, split.values())) == len(graphs)
    assert all(c.split('/')[0] == family for c in split['test'])
    assert all(c.split('/')[0] != family for s in ('train', 'val') for c in split[s])
    save_json(run / 'split.json', split)
    logger = logging.getLogger(family)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.FileHandler(run / 'train.log'), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s'))
        logger.addHandler(handler)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda:0')
    scaler = TargetScaler.fit([graphs[c] for c in split['train']], GEOMETRY).to(device)
    model = (GeometryModel(dims) if model_factory is None else
             model_factory(dims, [graphs[c] for c in split['train']], scaler)).to(device)
    variant = MODEL_VARIANT if metadata is None else metadata['arm']
    if metadata is not None:
        save_json(run / 'model_config.json', metadata)
    save_json(run / 'scaler.json', {t: {'mean': a.tolist(), 'scale': b.tolist()} for t, (a,b) in scaler.stats.items()})
    loaders = {s: DataLoader([graphs[c] for c in split[s]], batch_size=32, shuffle=s=='train',
                            generator=(torch.Generator().manual_seed(args.seed+2718) if metadata is not None else None),
                            num_workers=0) for s in ('train', 'val')}
    logger.info('Geometry-only | physical GPU%s=%s (logical cuda:0) | Seed=%d | heldout=%s | Train=%d Val=%d Test=%d',
                os.environ.get('CUDA_VISIBLE_DEVICES', '0'), torch.cuda.get_device_name(0), args.seed, family,
                *(len(split[s]) for s in ('train','val','test')))
    logger.info('hidden128 layers4 dropout0.2 | Adam lr2e-4 StepLR40 gamma0.5 | epochs=%d batch32', args.epochs)
    logger.info('Parameters=%d | only geometry MSE; no RC heads/loss | config=%s', sum(p.numel() for p in model.parameters()), metadata)
    logger.info('Model variant=%s | Loss=mean of 9 standardized net-column MSEs; no spacing task', variant)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)
    best, best_epoch, history = float('inf'), -1, []
    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for graph in loaders['train']:
            graph = graph.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(graph, model(graph), GEOMETRY, scaler, 'mse')
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val = evaluate(model, loaders['val'], scaler, device)
        logger.info('Epoch %3d | Train batch-mean MSE %.6f | Val MSE %.6f MAE %.6f R2 %.6f',
                    epoch, sum(losses)/len(losses), val['mse'], val['mae'], val['r2'])
        history.append({'epoch': epoch, 'train_batch_mean_mse': sum(losses)/len(losses), **val})
        if val['mse'] < best:
            best, best_epoch = val['mse'], epoch
            torch.save({'model': model.state_dict(), 'scaler': scaler.to('cpu').stats,
                        'input_dims': dims, 'epoch': epoch, 'val': val, 'split': split,
                        'architecture': type(model).__name__, 'model_variant': variant,
                        'model_config': metadata,
                        'targets': {t: list(s[3]) for t,s in GEOMETRY.items()},
                        'seed': args.seed}, run / 'best_geometry.pt')
        scheduler.step()
        if metadata is not None and ((epoch + 1) % 10 == 0 or epoch == args.epochs - 1):
            # Recovery state is separate from the validation-selected checkpoint.
            checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                          'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best_epoch': best_epoch,
                          'best_val_mse': best, 'scaler': scaler.to('cpu').stats, 'split': split,
                          'input_dims': dims, 'model_config': metadata, 'history': history,
                          'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                          'python_rng': random.getstate()}
            torch.save(checkpoint, run / 'last_training.tmp')
            (run / 'last_training.tmp').replace(run / 'last_training.pt')
        save_json(status_path or root / 'status.json', {'stage': 'training', 'family': family, 'epoch': epoch,
                                       'epochs': args.epochs, 'pid': os.getpid(), 'run': str(run)})
    ckpt = torch.load(run / 'best_geometry.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    reproduced = evaluate(model, loaders['val'], scaler, device)
    assert math.isclose(reproduced['mse'], best, rel_tol=1e-6, abs_tol=1e-8)
    logger.info('训练结束，最佳 Epoch=%d Val MSE=%.9g；现在进行一次测试', best_epoch, best)
    report = test_cases(model, split['test'], graphs, scaler, device, run, logger)
    report.update(model_variant=variant, model_config=metadata,
                  parameters=sum(p.numel() for p in model.parameters()),
                  best_epoch=best_epoch, validation=reproduced, seconds=time.time()-start,
                  counts={s: len(ids) for s, ids in split.items()}, checkpoint_sha256=digest(run/'best_geometry.pt'))
    save_json(run / 'evaluation.json', report)
    save_csv(run / 'history.csv', history)
    save_json(run / 'complete.json', {'status': 'complete', 'best_epoch': best_epoch})
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    return [{'family': family, **r} for r in report['equal_circuit_physical']]
