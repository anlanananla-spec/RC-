#!/usr/bin/env python3
"""Standalone LI-M5 v2 training/inference; no historical experiment scheduler."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace
from utils import read, save, sha, write_csv

HERE = Path(__file__).resolve().parent
FAMILIES = ('five_transistors_ota', 'ahuja_ota', 'miller_ota', 'ota_ff', 'ota_lpf')
TARGETS = ('Cg', 'Cc', 'Reff')
DEFAULT_DATA = HERE.parents[1] / '数据集_LI_M5_v2'










def prepare(args):
    """Prepare only the requested 45+45 downstream tasks. Does not train."""
    data = args.data_dir.resolve()
    families = [FAMILIES[0]] if args.smoke else list(FAMILIES)
    seeds = [45] if args.smoke else args.seeds
    if len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be unique')
    splits = {f: read(HERE / 'networks' / 'splits' / (f + '.json')) for f in families}
    for split in splits.values():
        flat = sum(split.values(), [])
        assert len(flat) == len(set(flat)) == 879
    all_ids = set(sum(next(iter(splits.values())).values(), []))
    paths = {p.parent.relative_to(data).as_posix(): p for p in data.glob('*/*/graph.pt')}
    if set(paths) != all_ids:
        raise ValueError('Dataset IDs differ from the fixed 879-case split; refusing silent resplitting')
    if args.smoke:
        splits = {f: {s: ids[:2] for s, ids in split.items()} for f, split in splits.items()}
        all_ids = set(sum(next(iter(splits.values())).values(), []))
    import torch
    from dataset import NODE_GEOMETRY
    expected = list(NODE_GEOMETRY['net_geometry'][3])
    manifest = {}
    for case in sorted(all_ids):
        path = paths[case]
        before = sha(path)
        graph = torch.load(path, map_location='cpu', weights_only=False)
        if graph.geometry_feature_names['net'] != expected:
            raise ValueError('Expected the 9-column LI-M5 v2 schema: ' + case)
        assert sha(path) == before
        manifest[case] = dict(path=str(path), sha256=before)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    save(root / 'manifest.json', manifest)
    for family, split in splits.items():
        for target in TARGETS:
            save(root / 'splits' / f'{target}_{family}.json', split)
    tasks = []
    for mode in ('assisted', 'direct'):
        for seed in seeds:
            for target in TARGETS:
                for family in families:
                    tasks.append(dict(mode=mode, batch=f'seed{seed}', seed=seed,
                                      target=target, family=family, slot='candidate',
                                      variant='late_residual', loss_kind='log_relative_mse_1',
                                      directory=f'{mode}/{target}/{family}/seed{seed}'))
    save(root / 'tasks.json', tasks)
    save(root / 'protocol.json', dict(epochs=1 if args.smoke else args.epochs,
         geometry_epochs=1 if args.smoke else args.geometry_epochs,
         smoke=False, smoke_test=args.smoke, families=families, seeds=seeds,
         stage1_seed=args.stage1_seed, total=len(tasks), data_dir=str(data),
         physical_columns=expected, reff_scope='pin_pin',
         note='Fixed stage1 per fold; seeds repeat downstream only. System comparison, not single-factor ablation.'))
    save(root / 'inputs.json', {})
    save(root / 'code_hashes.json', {str(p.relative_to(HERE)): sha(p)
         for p in sorted(HERE.rglob('*.py')) if 'runs' not in p.relative_to(HERE).parts})
    print(json.dumps(dict(root=str(root), cases=len(manifest), downstream_tasks=len(tasks),
                         geometry_runs=len(families), stage='prepared'), ensure_ascii=False))


def audit(root):
    for name, expected in read(root / 'code_hashes.json').items():
        if sha(HERE / name) != expected:
            raise ValueError('Code changed since prepare: ' + name)


def setup_gpu(gpu):
    # Called before importing torch or any model module.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f'GPU {gpu} unavailable; training has no CPU fallback')
    torch.set_num_threads(2)


def selected_families(args, protocol):
    families = protocol['families'] if args.family == 'all' else [args.family]
    if not set(families) <= set(protocol['families']):
        raise ValueError('Family not present in this prepared run')
    return families


def stage1_path(root, family, protocol):
    seed = protocol['stage1_seed']
    return root / 'geometry' / family / f'test_{family}/runs/baseline_seed{seed}/best_geometry.pt'


def geometry(args):
    root = args.root.resolve(); audit(root)
    protocol = read(root / 'protocol.json'); setup_gpu(args.gpu)
    from dataset import NODE_GEOMETRY, NODE_TYPES, STRUCTURE, read_graph
    from networks.geometry_enhancements import build_model, ARMS
    from networks.train_geometry import run_fold
    from networks.verify_geometry_run import verify
    manifest = read(root / 'manifest.json')
    graphs = {}
    for case, entry in manifest.items():
        assert sha(entry['path']) == entry['sha256']
        graph = read_graph(Path(entry['path']), targets=NODE_GEOMETRY)
        for relation in list(graph.edge_types):
            if relation not in STRUCTURE:
                del graph[relation]
        graphs[case] = graph
    dims = {n: next(iter(graphs.values()))[n].x.shape[1] for n in NODE_TYPES}
    for family in selected_families(args, protocol):
        job = root / 'geometry' / family
        split = read(root / 'splits' / f'Cg_{family}.json')
        seed = protocol['stage1_seed']
        run_fold(family, graphs, SimpleNamespace(seed=seed, epochs=protocol['geometry_epochs']),
                 job, dims, status_path=job / 'status.json', split_override=split,
                 metadata=dict(arm='context_jk', options=ARMS['context_jk'], seed=seed,
                               physical_gpu=args.gpu, shuffle_seed=seed + 2718),
                 model_factory=lambda d, train, scaler: build_model('context_jk', d, train, scaler))
        verify(job, expected_cases=len(split['test']))
        save(job / 'complete.json', dict(stage='complete', checkpoint=str(stage1_path(root, family, protocol))))


def cache(args):
    root = args.root.resolve(); audit(root)
    protocol = read(root / 'protocol.json'); setup_gpu(args.gpu)
    import torch
    from model import cache_graph
    from dataset import RC, NODE_GEOMETRY, read_graph
    from networks.geometry_enhancements import build_model
    manifest = read(root / 'manifest.json')
    families = selected_families(args, protocol)
    if args.stage1 and len(families) != 1:
        raise ValueError('--stage1 requires one explicit --family')
    for family in families:
        path = args.stage1.resolve() if args.stage1 else stage1_path(root, family, protocol)
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        split = read(root / 'splits' / f'Cg_{family}.json')
        assert checkpoint['split'] == split
        assert checkpoint['seed'] == protocol['stage1_seed']
        assert checkpoint['model_config']['arm'] == 'context_jk'
        assert checkpoint['targets']['net_geometry'] == list(NODE_GEOMETRY['net_geometry'][3])
        backbone = build_model('context_jk', checkpoint['input_dims']).cuda().eval()
        backbone.load_state_dict(checkpoint['model'], strict=True)
        backbone.requires_grad_(False)
        output = {}
        for case, entry in manifest.items():
            assert sha(entry['path']) == entry['sha256']
            graph = read_graph(Path(entry['path']), targets=RC).cuda()
            cached = cache_graph(backbone, graph)
            for stores, key, mask, _ in RC.values():
                for store in stores:
                    cached[store][key] = graph[store][key]
                    cached[store][mask] = graph[store][mask]
            assert 'geometry_y' not in cached['net']
            output[case] = cached.cpu()
        job = root / 'cache' / family
        job.mkdir(parents=True, exist_ok=False)
        torch.save(output, job / 'features.pt')
        torch.save(dict(stage1=checkpoint, split=split, kind='stage1_input_bundle'), job / 'bundle.pt')
        save(job / 'split.json', split)
        save(job / 'audit.json', dict(stage1=str(path), stage1_sha256=sha(path),
             cases=len(output), physical_truth_in_cache=False,
             external_checkpoint=bool(args.stage1),
             note='For external checkpoints, caller must verify training dataset provenance.'))
        entry = dict(cache=str(job / 'features.pt'), checkpoint=str(job / 'bundle.pt'), split=str(job / 'split.json'))
        for key in list(entry):
            entry[key + '_sha256'] = sha(entry[key])
        inputs = read(root / 'inputs.json')
        for target in TARGETS:
            inputs[target + '/' + family] = entry
        save(root / 'inputs.json', inputs)
        print('Cached', family, len(output), 'graphs', flush=True)


def train(args):
    root = args.root.resolve(); audit(root)
    protocol = read(root / 'protocol.json')
    families = selected_families(args, protocol)
    seeds = args.seeds or protocol['seeds']
    if not set(seeds) <= set(protocol['seeds']):
        raise ValueError('Seed not present in prepared tasks')
    tasks = read(root / 'tasks.json')
    for i, task in enumerate(tasks):
        if task['family'] not in families or task['seed'] not in seeds or task['target'] not in args.targets:
            continue
        if args.mode != 'both' and task['mode'] != args.mode:
            continue
        job = root / task['directory']
        if (job / 'verified.json').exists():
            for name, expected in read(job / 'verified.json')['outputs_sha256'].items():
                assert sha(job / name) == expected
            print('Verified; skip', task['directory'], flush=True)
            continue
        if (job / 'run').exists():
            raise RuntimeError('Incomplete run exists; preserve it and use a new output directory: ' + str(job))
        if task['mode'] == 'assisted' and task['target'] + '/' + task['family'] not in read(root / 'inputs.json'):
            raise RuntimeError('Generate the stage1 feature cache before assisted training')
        print('Training', task['directory'], 'GPU', args.gpu, flush=True)
        subprocess.run([sys.executable, str(HERE / 'main.py'), '_worker', '--root', str(root),
                        '--index', str(i), '--gpu', str(args.gpu)], check=True)
    report(SimpleNamespace(root=root))


def worker(args):
    root = args.root.resolve(); audit(root); setup_gpu(args.gpu)
    task = read(root / 'tasks.json')[args.index]
    if task['mode'] == 'assisted':
        from networks.train_fixed_log_repeats import worker as execute
    else:
        from networks.train_direct_topology_rc import worker as execute
    execute(root, args.index, args.gpu)


def report(args):
    root = args.root.resolve(); protocol = read(root / 'protocol.json')
    rows = []
    for task in read(root / 'tasks.json'):
        job = root / task['directory']
        if not (job / 'verified.json').exists():
            continue
        evaluation = read(job / 'run/evaluation.json')
        metric = evaluation['equal_circuit_fixed_log']
        rows.append(dict(mode=task['mode'], target=task['target'], family=task['family'],
                         seed=task['seed'], r2=metric['r2'], mae=metric['mae'],
                         n_case=metric['n_case'], n_case_r2=metric['n_case_r2']))
    groups = []
    for key in sorted({(r['mode'], r['target'], r['family']) for r in rows}):
        rr = [r for r in rows if (r['mode'], r['target'], r['family']) == key]
        groups.append(dict(mode=key[0], target=key[1], family=key[2], n_seed=len(rr),
                           r2_mean=statistics.mean(r['r2'] for r in rr),
                           r2_seed_std=statistics.stdev(r['r2'] for r in rr) if len(rr) > 1 else None,
                           mae_mean=statistics.mean(r['mae'] for r in rr)))
    overall = []
    for mode in ('assisted', 'direct'):
        for target in TARGETS:
            group = [r for r in groups if r['mode'] == mode and r['target'] == target]
            if len(group) == len(protocol['families']) and all(r['n_seed'] == len(protocol['seeds']) for r in group):
                overall.append(dict(mode=mode, target=target, r2_mean=statistics.mean(r['r2_mean'] for r in group),
                                    mae_mean=statistics.mean(r['mae_mean'] for r in group)))
    write_csv(root / 'all_runs.csv', rows)
    write_csv(root / 'summary_by_family.csv', groups)
    write_csv(root / 'summary.csv', overall)
    lines = [f"Completed {len(rows)}/{protocol['total']} downstream runs",
             'SMOKE TEST ONLY' if protocol['smoke_test'] else 'Normalized test metrics; equal circuits, seeds, then families.']
    lines += [f"{r['mode']} {r['target']}: R2={r['r2_mean']:.6f}, MAE={r['mae_mean']:.6f}" for r in overall]
    (root / 'RESULTS.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def predict(args):
    import torch
    from dataset import read_graph, CAP, PIN_RES
    from model import load_predictor, normalized_prediction
    torch.set_num_threads(2)
    if args.output.exists():
        raise FileExistsError(args.output)
    model = load_predictor(args.checkpoint, args.device)
    # targets={} deliberately avoids requiring/reading any ground-truth labels.
    graph = read_graph(args.graph, targets={}).to(args.device)
    with torch.no_grad():
        values = model(graph)[model.target].cpu().double().reshape(-1)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite predictions')
    normalized = normalized_prediction(values, model.target)
    endpoints = None if model.target == 'Cg' else graph[CAP if model.target == 'Cc' else PIN_RES].edge_index.cpu()
    rows = [dict(target=model.target, row=i, source=int(endpoints[0, i]) if endpoints is not None else i,
                 destination=int(endpoints[1, i]) if endpoints is not None else '',
                 physical_value=float(v), unit='ohm' if model.target == 'Reff' else 'F',
                 normalized_value=float(normalized[i])) for i, v in enumerate(values)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)
    print('Predicted', len(rows), model.target, 'values ->', args.output)
