"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch import nn


from torch.nn import functional as F


from torch_geometric.nn import SAGEConv


from dataset import CAP, PIN_RES, NODE_TYPES, STRUCTURE


from networks.geometry_enhancements import build_model


from networks.mean_rc_model import selected_spec


from layer import mlp, symmetric_pair


class DirectTopologyRC(nn.Module):
    def __init__(self, target, dims, transform, train_graphs=None):
        super().__init__()
        assert target in ('Cg', 'Cc', 'Reff')
        self.target = target
        self.spec = selected_spec(target, 1)
        if target == 'Reff':
            self.spec = ((PIN_RES,), *self.spec[1:])
        self.transform = transform
        self.backbone = build_model('context_jk', dims, train_graphs)
        del self.backbone.net_geometry_head
        self.net_norm = nn.LayerNorm(128)
        if target == 'Cc':
            self.pair_projection = nn.Linear(384, 128)
            self.pair_norm = nn.LayerNorm(128)
        elif target == 'Reff':
            self.pin_context = SAGEConv((128, 128), 128, aggr='mean',
                                       root_weight=False, bias=False)
            self.pin_norm = nn.LayerNorm(128)
        self.output_head = mlp(384 if target == 'Reff' else 128, 128, 1, .2)
        with torch.no_grad():
            u = self.transform.mean.clamp_min(1e-4)
            self.output_head[-1].weight.mul_(.01)
            self.output_head[-1].bias.copy_(u + torch.log(-torch.expm1(-u)))
        assert not any('geometry' in n for n, _ in self.named_parameters())

    def log_prediction(self, graph):
        net, state = self.backbone.encode_net(graph, return_state=True)
        net = self.net_norm(net)
        if self.target == 'Cg':
            features = net
        elif self.target == 'Cc':
            a, b = graph[CAP].edge_index
            features = self.pair_norm(self.pair_projection(symmetric_pair(net[a], net[b])))
        else:
            pin = state['pin']
            pin = self.pin_norm(pin + self.pin_context(
                (net, pin), graph[('net', 'connected_by', 'pin')].edge_index))
            a, b = graph[PIN_RES].edge_index
            features = symmetric_pair(pin[a], pin[b])
        return F.softplus(self.output_head(features).double())

    def forward(self, graph):
        return {self.target: self.transform.unit * torch.expm1(self.log_prediction(graph))}


def assert_input_schema(graph, target):
    """No cached embeddings, physical labels or unrelated targets are admitted."""
    spec = selected_spec(target, 1)
    for node in NODE_TYPES:
        allowed = {'x', 'num_nodes'}
        if node in spec[0]:
            allowed.update(spec[1:3])
        assert set(graph[node].keys()) <= allowed, (node, list(graph[node].keys()))
    for edge in graph.edge_types:
        allowed = {'edge_index'}
        if edge in spec[0]:
            allowed.update(spec[1:3])
        assert set(graph[edge].keys()) <= allowed, (edge, list(graph[edge].keys()))
    assert all(edge in graph.edge_types for edge in STRUCTURE)
