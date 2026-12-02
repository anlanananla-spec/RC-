"""节点特征变换和仅训练集拟合的归一化。"""
import torch
from torch import nn

def transform_features(node, x):
    x = x.double()
    if node == 'device':
        # Documented schema: [NMOS, PMOS, cap, W(m), L(m), nf, res, R(ohm)].
        x = x * x.new_tensor([1,1,1,1e6,1e6,1,1,1e-3])
        idx = [3,4,5,7]
        x = x.clone()
        x[:,idx] = x[:,idx].sign() * x[:,idx].abs().log1p()
    elif node == 'net':
        x = x.sign() * x.abs().log1p()
    return x


class InputNormalizer(nn.Module):
    def __init__(self, dims, train_graphs=None):
        super().__init__()
        for node, width in dims.items():
            mean, scale = torch.zeros(width), torch.ones(width)
            if train_graphs is not None:
                x = torch.cat([transform_features(node, g[node].x) for g in train_graphs])
                if len(x):
                    mean = x.mean(0)
                    std = x.std(0, correction=0)
                    scale = torch.where(std > 1e-8, std, torch.ones_like(std))
            self.register_buffer(node+'_mean', mean.float())
            self.register_buffer(node+'_scale', scale.float())

    def forward(self, node, x):
        return ((transform_features(node, x) - getattr(self,node+'_mean')) /
                getattr(self,node+'_scale')).float()
