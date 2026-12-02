#!/usr/bin/env python3
"""训练和预测入口；运行 python main.py --help。"""
import argparse
from pathlib import Path
from train import (DEFAULT_DATA, FAMILIES, TARGETS, prepare, geometry, cache, train, worker, predict, report)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare', help='validate new dataset, save splits and 90-task plan; no training')
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[45, 46, 47])
    p.add_argument('--stage1-seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--geometry-epochs', type=int, default=150)
    p.add_argument('--smoke', action='store_true', help='6 circuits, 1 seed, 1 epoch; not scientific results')
    for name in ('geometry', 'cache', 'train', '_worker', 'report'):
        p = commands.add_parser(name)
        p.add_argument('--root', type=Path, required=True)
        if name != 'report':
            p.add_argument('--gpu', type=int, choices=[2, 3, 4], default=4)
        if name in ('geometry', 'cache', 'train'):
            p.add_argument('--family', choices=['all', *FAMILIES], default='all')
        if name == 'cache':
            p.add_argument('--stage1', type=Path, help='optional trusted stage1 checkpoint matching this fold and dataset')
        if name == 'train':
            p.add_argument('--mode', choices=['assisted', 'direct', 'both'], default='both')
            p.add_argument('--targets', choices=TARGETS, nargs='+', default=list(TARGETS))
            p.add_argument('--seeds', type=int, nargs='+')
        if name == '_worker':
            p.add_argument('--index', type=int, required=True)
    p = commands.add_parser('predict', help='inference from best_rc.pt and an unlabeled graph')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--graph', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu', help='cpu or logical cuda:0, etc.; inference only')
    args = parser.parse_args()
    if args.command == 'prepare' and min(args.epochs, args.geometry_epochs) < 1:
        parser.error('Epochs must be positive')
    {'prepare': prepare, 'geometry': geometry, 'cache': cache, 'train': train,
     '_worker': worker, 'predict': predict, 'report': report}[args.command](args)


if __name__ == "__main__":
    main()
