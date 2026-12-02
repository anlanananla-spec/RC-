"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch import nn


from torch.nn import functional as F


from torch_geometric.nn import HeteroConv, GATv2Conv


from node_encoder import InputNormalizer

from dataset import NODE_TYPES, STRUCTURE


from networks.geometry_model import GeometryModel


from layer import HeteroSAGEBlock, mlp


ARMS = {
    'baseline': {},
    'input_scaled': {'normalize': True},
    'context_jk': {'normalize': True, 'context': True},
    'typed_attention': {'normalize': True, 'attention': True},
    'physical_heads': {'normalize': True, 'physical': True},
    'full': {'normalize': True, 'context': True, 'attention': True, 'physical': True},
}






class AttentionBlock(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.conv = HeteroConv({r: GATv2Conv((hidden,hidden), hidden//4, heads=4,
                             dropout=dropout, add_self_loops=False) for r in STRUCTURE}, aggr='sum')
        self.post = nn.ModuleDict({n: nn.Sequential(nn.PReLU(),nn.Dropout(dropout)) for n in NODE_TYPES})
        self.norm = nn.ModuleDict({n: nn.LayerNorm(hidden) for n in NODE_TYPES})

    def forward(self, state, edges):
        messages = self.conv(state,edges)
        return {n:self.norm[n](x+self.post[n](messages[n])) for n,x in state.items()}


class EnhancedGeometryModel(nn.Module):
    def __init__(self, dims, config, train_graphs=None, scaler=None, hidden=128, layers=4, dropout=0.2):
        super().__init__()
        self.config = dict(config)
        self.normalizer = InputNormalizer(dims,train_graphs)
        self.input_projection = nn.ModuleDict({n:nn.Sequential(nn.Linear(dims[n],hidden),nn.PReLU(),
                                                              nn.LayerNorm(hidden)) for n in NODE_TYPES})
        block = AttentionBlock if config.get('attention') else HeteroSAGEBlock
        self.encoder = nn.ModuleList(block(hidden,dropout) for _ in range(layers))
        if config.get('context'):
            self.layer_weights = nn.Parameter(torch.zeros(layers+1))
            self.context_projection = mlp(4*hidden+4,hidden,hidden,dropout)
            self.context_gate = nn.Linear(2*hidden,hidden)
            self.context_norm = nn.LayerNorm(hidden)
        if config.get('physical'):
            self.positive_heads = nn.ModuleList(mlp(hidden,hidden,1,dropout) for _ in range(3))
            self.fraction_head = mlp(hidden,hidden,6,dropout)
            mean, scale = (torch.zeros(9),torch.ones(9)) if scaler is None else scaler.stats['net_geometry']
            self.register_buffer('target_mean',mean.detach().float().clone())
            self.register_buffer('target_scale',scale.detach().float().clone())
            # Start near the train-only mean, without exploding softplus inverse.
            with torch.no_grad():
                ratio = (self.target_mean[:3]/self.target_scale[:3]).clamp_min(1e-4)
                bias = ratio + torch.log(-torch.expm1(-ratio))
                for j,head in enumerate(self.positive_heads):
                    head[-1].bias.copy_(bias[j:j+1])
                fractions = self.target_mean[3:].clamp_min(1e-6)
                self.fraction_head[-1].bias.copy_((fractions/fractions.sum()).log())
        else:
            self.net_geometry_head = mlp(hidden,hidden,9,dropout)

    def graph_context(self, graph, state):
        # Pool each graph separately, never across disconnected batch members.
        num_graphs = graph.num_graphs if hasattr(graph,'num_graphs') else 1
        pools, sizes = [], []
        for node in NODE_TYPES:
            x = state[node]
            batch = graph[node].get('batch',torch.zeros(x.size(0),dtype=torch.long,device=x.device))
            counts = torch.bincount(batch,minlength=num_graphs).to(x.dtype).unsqueeze(1)
            total = x.new_zeros((num_graphs,x.size(1)))
            total.index_add_(0,batch,x)
            pools.append(total/counts.clamp_min(1))
            sizes.append(counts.log1p())
        context = self.context_projection(torch.cat(pools+sizes,dim=1))
        batch = graph['net'].get('batch',torch.zeros(state['net'].size(0),dtype=torch.long,device=context.device))
        return context[batch]

    def encode_net(self, graph, return_state=False):
        state = {n:self.input_projection[n](self.normalizer(n,graph[n].x)) for n in NODE_TYPES}
        edges = {r:graph[r].edge_index for r in STRUCTURE}
        levels = [state['net']]
        for block in self.encoder:
            state = block(state,edges)
            levels.append(state['net'])
        net = state['net']
        if self.config.get('context'):
            weights = self.layer_weights.softmax(0)
            net = (torch.stack(levels)*weights[:,None,None]).sum(0)
            context = self.graph_context(graph,state)
            gate = self.context_gate(torch.cat([net,context],dim=1)).sigmoid()
            net = self.context_norm(net+gate*context)
        return (net, state) if return_state else net

    def forward(self, graph):
        net = self.encode_net(graph)
        if self.config.get('physical'):
            positive = F.softplus(torch.cat([head(net) for head in self.positive_heads],dim=1))
            fractions = self.fraction_head(net).softmax(-1)
            # Existing evaluator expects standardized outputs, not physical values.
            prediction = torch.cat([positive-self.target_mean[:3]/self.target_scale[:3],
                                    (fractions-self.target_mean[3:])/self.target_scale[3:]],dim=1)
        else:
            prediction = self.net_geometry_head(net)
        return {'net_geometry':prediction}


def build_model(arm, dims, train_graphs=None, scaler=None):
    if arm == 'baseline':
        return GeometryModel(dims)
    return EnhancedGeometryModel(dims,ARMS[arm],train_graphs,scaler)
