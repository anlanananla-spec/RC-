"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch import nn


from torch_geometric.nn import HeteroConv, SAGEConv


from dataset import NODE_TYPES, STRUCTURE


def mlp(input_dim, hidden, output_dim, dropout):
    return nn.Sequential(
        nn.Linear(input_dim, hidden),
        nn.PReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, output_dim),
    )


def symmetric_pair(left, right):
    return torch.cat((left + right, (left - right).abs(), left * right), dim=-1)


class HeteroSAGEBlock(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.conv = HeteroConv({
            relation: SAGEConv((hidden, hidden), hidden, aggr="mean")
            for relation in STRUCTURE
        }, aggr="sum")
        self.post = nn.ModuleDict({
            node: nn.Sequential(nn.PReLU(), nn.Dropout(dropout))
            for node in NODE_TYPES
        })
        self.norm = nn.ModuleDict({node: nn.LayerNorm(hidden) for node in NODE_TYPES})

    def forward(self, state, edge_index):
        messages = self.conv(state, edge_index)
        return {
            node: self.norm[node](value + self.post[node](messages[node]))
            for node, value in state.items()
        }


class ResidualGeometryGate(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gate = nn.Linear(2 * hidden, hidden)

    def forward(self, topology, geometry):
        weight = self.gate(torch.cat((topology, geometry), dim=-1)).sigmoid()
        return weight * geometry
