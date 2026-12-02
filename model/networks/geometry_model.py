"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

from torch import nn


from dataset import NET_GEOMETRY_COLUMNS, NODE_TYPES, STRUCTURE


from layer import HeteroSAGEBlock, mlp


MODEL_VARIANT = 'net_geometry_only_v1'


class GeometryModel(nn.Module):
    def __init__(self, input_dims, hidden=128, layers=4, dropout=0.2):
        super().__init__()
        self.input_projection = nn.ModuleDict({
            node: nn.Sequential(nn.Linear(input_dims[node], hidden), nn.PReLU(), nn.LayerNorm(hidden))
            for node in NODE_TYPES
        })
        self.encoder = nn.ModuleList(HeteroSAGEBlock(hidden, dropout) for _ in range(layers))
        self.net_geometry_head = mlp(hidden, hidden, len(NET_GEOMETRY_COLUMNS), dropout)

    def forward(self, graph):
        # Preserve original first-stage inputs/units; labels never enter forward.
        state = {node: self.input_projection[node](graph[node].x) for node in NODE_TYPES}
        edges = {relation: graph[relation].edge_index for relation in STRUCTURE}
        for block in self.encoder:
            state = block(state, edges)
        net = state['net']
        return {'net_geometry': self.net_geometry_head(net)}
