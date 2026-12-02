"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch import nn


from torch_geometric.data import HeteroData


from dataset import RC_COLUMNS


from networks.geometry_enhancements import build_model


from layer import ResidualGeometryGate, mlp


class CgHead(nn.Module):
    def __init__(self, hidden=128, dropout=0.2):
        super().__init__()
        self.geometry_embedding = mlp(9, hidden, hidden, dropout)
        self.geometry_gate = ResidualGeometryGate(hidden)
        self.norm = nn.LayerNorm(hidden)
        self.cg = mlp(hidden, hidden, len(RC_COLUMNS), dropout)

    def features(self, topology, predicted_geometry):
        update = self.geometry_gate(topology, self.geometry_embedding(predicted_geometry))
        return self.norm(topology + update)

    def predict(self, topology, predicted_geometry):
        return {'Cg': self.cg(self.features(topology, predicted_geometry))}

    def forward(self, graph):
        return self.predict(graph['net'].topology_embedding, graph['net'].predicted_geometry)


class FrozenGeometryCg(nn.Module):
    """Raw graph inference wrapper; forward never reads any supervision labels."""
    def __init__(self, geometry_checkpoint):
        super().__init__()
        assert geometry_checkpoint['model_config']['arm'] == 'context_jk'
        self.backbone = build_model('context_jk', geometry_checkpoint['input_dims'])
        self.backbone.load_state_dict(geometry_checkpoint['model'], strict=True)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head = CgHead()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # Freeze dropout as well as gradients.
        return self

    @torch.no_grad()
    def features(self, graph):
        net = self.backbone.encode_net(graph)
        geometry = self.backbone.net_geometry_head(net)
        return net, geometry

    def forward(self, graph):
        return self.head.predict(*self.features(graph))

    @torch.no_grad()
    def cache(self, graph):
        net, geometry = self.features(graph)
        cached = HeteroData()
        cached['net'].num_nodes = net.shape[0]
        cached['net'].topology_embedding = net
        cached['net'].predicted_geometry = geometry
        return cached
