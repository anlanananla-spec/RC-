"""图数据集与可复现的批次加载。"""
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader

from dataset import read_graph


class CircuitDataset(Dataset):
    """按case ID加载图；targets={}时只加载推理所需输入。"""

    def __init__(self, data_dir, case_ids, targets=None):
        self.data_dir = Path(data_dir)
        self.case_ids = list(case_ids)
        self.targets = targets

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, index):
        return read_graph(self.data_dir / self.case_ids[index] / 'graph.pt', targets=self.targets)


def make_loader(items, *, training=False, seed=45, batch_size=32):
    """训练批次打乱，验证/测试不打乱；与现有训练的随机序列约定一致。"""
    return DataLoader(items, batch_size=batch_size, shuffle=training, num_workers=0,
                      generator=torch.Generator().manual_seed(seed + 2718))


__all__ = ['CircuitDataset', 'DataLoader', 'make_loader']
