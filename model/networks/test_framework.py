"""Small CPU tests; optionally compare predictions to existing trusted runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch_geometric.data import Batch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import load_predictor, normalized_prediction
from dataset import read_graph, NODE_GEOMETRY, PIN_RES
from networks.direct_topology_rc import DirectTopologyRC
from networks.mean_rc_model import SelectedLogTransform

HERE = Path(__file__).resolve().parents[1]


def check_run(run, data):
    model = load_predictor(run / 'best_rc.pt')
    with (run / 'test_predictions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    case = rows[0]['case']
    rows = [r for r in rows if r['case'] == case and r['column'] == 'mean']
    graph = read_graph(data / case / 'graph.pt', targets={})
    assert all('geometry_y' not in graph[n] for n in graph.node_types)
    assert all('edge_label' not in graph[e] for e in graph.edge_types)
    with torch.no_grad():
        prediction = model(graph)[model.target].flatten()
        batch_prediction = model(Batch.from_data_list([graph, graph]))[model.target].flatten()
    torch.testing.assert_close(batch_prediction[:len(prediction)], prediction, rtol=2e-4, atol=1e-20)
    index = torch.tensor([int(r['target_index']) for r in rows])
    expected = torch.tensor([float(r['prediction']) for r in rows], dtype=torch.float64)
    actual = normalized_prediction(prediction[index], model.target)
    wanted = normalized_prediction(expected, model.target)
    torch.testing.assert_close(actual, wanted, rtol=2e-4, atol=2e-6)
    if model.target == 'Reff':
        assert len(prediction) == graph[PIN_RES].edge_index.shape[1]
        assert model.spec[0] == (PIN_RES,)
    print('PASS checkpoint + label-free inference + batch consistency:', run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=HERE.parents[1] / '数据集_LI_M5_v2')
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--smoke-root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = json.loads((HERE / 'networks' / 'provenance.json').read_text())
    for name, record in provenance.items():
        assert hashlib.sha256((HERE / record['export_path']).read_bytes()).hexdigest() == record['export_sha256']
    print('PASS extracted core provenance hashes:', len(provenance), 'modules')
    assert len(NODE_GEOMETRY['net_geometry'][3]) == 9
    splits = [json.loads(p.read_text()) for p in sorted((HERE / 'networks' / 'splits').glob('*.json'))]
    assert len(splits) == 5
    all_ids = set(sum(splits[0].values(), []))
    for split in splits:
        flat = sum(split.values(), [])
        assert len(flat) == len(set(flat)) == len(all_ids) == 879
        assert set(flat) == all_ids
    graph = read_graph(args.data_dir / splits[0]['test'][0] / 'graph.pt', targets={})
    dims = {n: graph[n].x.shape[1] for n in graph.node_types}
    for target in ('Cg', 'Cc', 'Reff'):
        model = DirectTopologyRC(target, dims, SelectedLogTransform(1)).eval()
        assert not any('geometry' in name for name, _ in model.named_parameters())
        values = model(graph)[target]
        assert values.ndim == 2 and values.shape[1] == 1 and torch.isfinite(values).all()
    print('PASS five-family splits, 9 physics columns, independent direct heads')
    if args.reference_root:
        for target in ('Cg', 'Cc', 'Reff'):
            for batch, slot in [('03_fixed_log', 'candidate'), ('04_direct', 'direct')]:
                check_run(args.reference_root / batch / 'seed45' / target / 'five_transistors_ota' / slot / 'run', args.data_dir)
    if args.smoke_root:
        tasks = json.loads((args.smoke_root / 'tasks.json').read_text())
        for task in tasks:
            assert (args.smoke_root / task['directory'] / 'verified.json').is_file()
            check_run(args.smoke_root / task['directory'] / 'run', args.data_dir)
    for name, module in list(sys.modules.items()):
        if name in {r['import_name'] for r in provenance.values()}:
            assert Path(module.__file__).resolve().is_relative_to(HERE)
    print('PASS independent local imports; all requested tests passed')


if __name__ == '__main__':
    main()
