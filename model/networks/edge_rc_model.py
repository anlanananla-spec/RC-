"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch import nn


from torch_geometric.data import HeteroData


from torch_geometric.nn import SAGEConv


from dataset import CAP, NODE_TYPES, RC_COLUMNS, RESISTANCE_RELATIONS, STRUCTURE


from networks.geometry_enhancements import build_model


from layer import ResidualGeometryGate, mlp, symmetric_pair


class EdgeRCHead(nn.Module):
    def __init__(self, target, hidden=128, dropout=0.2):
        super().__init__()
        if target not in ('Cc', 'Reff'):
            raise ValueError(target)
        self.target = target
        self.geometry_embedding = mlp(9, hidden, hidden, dropout)
        self.geometry_gate = ResidualGeometryGate(hidden)
        if target == 'Cc':
            self.net_norm = nn.LayerNorm(hidden)
            self.pair_projection = nn.Linear(3*hidden, hidden)
            self.pair_norm = nn.LayerNorm(hidden)
            self.output_head = mlp(hidden, hidden, len(RC_COLUMNS), dropout)
        else:
            self.pin_context = SAGEConv((hidden,hidden), hidden, aggr='mean', root_weight=False, bias=False)
            self.port_context = SAGEConv((hidden,hidden), hidden, aggr='mean', root_weight=False, bias=False)
            self.pin_norm = nn.LayerNorm(hidden)
            self.port_norm = nn.LayerNorm(hidden)
            self.output_head = mlp(3*hidden, hidden, len(RC_COLUMNS), dropout)

    def features(self, graph):
        net = graph['net'].topology_embedding
        update = self.geometry_gate(net, self.geometry_embedding(graph['net'].predicted_geometry))
        if self.target == 'Cc':
            net = self.net_norm(net + update)
            left, right = graph[CAP].edge_index
            pair = self.pair_norm(self.pair_projection(symmetric_pair(net[left], net[right])))
        else:
            pin, port = (graph[n].topology_embedding for n in ('pin', 'port'))
            pin = self.pin_norm(pin + self.pin_context((update,pin),graph[('net','connected_by','pin')].edge_index))
            port = self.port_norm(port + self.port_context((update,port),graph[('net','has_port','port')].edge_index))
            terminals = {'pin':pin, 'port':port}
            pairs = []
            # Same relation concatenation order as dataset.task_targets.
            for relation in RESISTANCE_RELATIONS:
                left, right = graph[relation].edge_index
                pairs.append(symmetric_pair(terminals[relation[0]][left], terminals[relation[2]][right]))
            pair = torch.cat(pairs,dim=0)
        return pair

    def forward(self, graph):
        return {self.target: self.output_head(self.features(graph))}


class FrozenGeometryEdgeRC(nn.Module):
    def __init__(self, geometry_checkpoint, target):
        super().__init__()
        assert geometry_checkpoint['model_config']['arm'] == 'context_jk'
        self.target = target
        self.backbone = build_model('context_jk', geometry_checkpoint['input_dims'])
        self.backbone.load_state_dict(geometry_checkpoint['model'], strict=True)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head = EdgeRCHead(target)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def cache(self, graph):
        net, state = self.backbone.encode_net(graph, return_state=True)
        state['net'] = net
        cached = HeteroData()
        for node in NODE_TYPES:
            cached[node].num_nodes = state[node].shape[0]
            cached[node].topology_embedding = state[node]
            # Preserve graph boundaries for direct batched inference.
            if 'batch' in graph[node]:
                cached[node].batch = graph[node].batch
        cached['net'].predicted_geometry = self.backbone.net_geometry_head(net)
        relations = (CAP,) if self.target == 'Cc' else (*STRUCTURE, *RESISTANCE_RELATIONS)
        for relation in relations:
            cached[relation].edge_index = graph[relation].edge_index
        return cached

    def forward(self, graph):
        return self.head(self.cache(graph))
