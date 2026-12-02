"""Checkpoint-compatible, label-free inference for the LI-M5 v2 models."""
from pathlib import Path
import sys


import torch
from torch import nn
from torch_geometric.data import HeteroData
from dataset import NODE_TYPES, STRUCTURE, CAP, PIN_RES, PORT_RES
from networks.geometry_enhancements import build_model
from networks.direct_topology_rc import DirectTopologyRC
from networks.cg_model import FrozenGeometryCg
from networks.edge_rc_model import FrozenGeometryEdgeRC
from networks.label_fusion_model import LabelFusionHead
from networks.mean_rc_model import SelectedLogTransform


@torch.no_grad()
def cache_graph(backbone, graph):
    """Cache predictions, never ground-truth physics or RC labels."""
    backbone.eval()
    net, state = backbone.encode_net(graph, return_state=True)
    state['net'] = net
    cached = HeteroData()
    for node in NODE_TYPES:
        cached[node].num_nodes = state[node].shape[0]
        cached[node].topology_embedding = state[node].detach()
        if 'batch' in graph[node]:
            cached[node].batch = graph[node].batch
    cached['net'].predicted_geometry = backbone.net_geometry_head(net).detach()
    for relation in (*STRUCTURE, CAP, PIN_RES, PORT_RES):
        cached[relation].edge_index = graph[relation].edge_index
    assert cached['net'].predicted_geometry.shape[1] == 9
    assert torch.isfinite(cached['net'].predicted_geometry).all()
    return cached


class PhysicsAssistedPredictor(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        target = checkpoint['config']['target']
        stage1 = checkpoint['stage1']
        frozen = FrozenGeometryCg(stage1) if target == 'Cg' else FrozenGeometryEdgeRC(stage1, target)
        self.backbone = frozen.backbone
        self.head = LabelFusionHead(target, checkpoint['config']['variant'],
                                    SelectedLogTransform(1), frozen.head)
        self.head.load_state_dict(checkpoint['model'], strict=True)
        self.target, self.spec = target, self.head.spec

    def forward(self, graph):
        return self.head(cache_graph(self.backbone, graph))


def load_predictor(checkpoint_path, device='cpu'):
    """Only load trusted local .pt files (PyTorch pickle serialization)."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    if 'stage1' in checkpoint:
        model = PhysicsAssistedPredictor(checkpoint)
    else:
        assert config['physical_labels_used'] is False
        model = DirectTopologyRC(config['target'], config['input_dims'], SelectedLogTransform(1))
        model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()


def normalized_prediction(values, target):
    if target in ('Cg', 'Cc'):
        return torch.log1p(values.double() * 1e15) / torch.log1p(values.new_tensor(1000., dtype=torch.float64))
    return torch.log1p(values.double()) / torch.log1p(values.new_tensor(150000., dtype=torch.float64))


__all__ = ["DirectTopologyRC", "PhysicsAssistedPredictor", "LabelFusionHead", "load_predictor", "cache_graph", "normalized_prediction"]
