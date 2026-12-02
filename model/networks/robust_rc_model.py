"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch import nn


from dataset import RC, task_targets


class LogTargetTransform(nn.Module):
    def __init__(self, unit=None, mean=None, scale=None):
        super().__init__()
        for name, default, value in (('unit',torch.ones(4),unit),
                                     ('mean',torch.zeros(4),mean),('scale',torch.ones(4),scale)):
            self.register_buffer(name,(default if value is None else value).detach().double().clone())

    @classmethod
    def fit(cls, graphs, target):
        pairs=[task_targets(g,RC[target]) for g in graphs]
        y=torch.cat([a for a,b in pairs]).double()
        mask=torch.cat([b for a,b in pairs])
        assert mask.any(0).all() and torch.isfinite(y[mask]).all() and (y[mask]>=0).all()
        # One physical unit for mean/max/min preserves their shared ordering.
        def positive_median(j):
            values=y[:,j][mask[:,j] & (y[:,j]>0)]
            return values.median() if len(values) else None
        base=positive_median(0)
        if base is None:
            base=torch.tensor(1.,dtype=torch.float64)
        variance=positive_median(1)
        if variance is None:
            variance=base.square()
        unit=torch.stack([base,variance,base,base])
        u=torch.log1p(torch.where(mask,y,0)/unit)
        means=torch.stack([u[:,j][mask[:,j]].mean() for j in range(4)])
        scales=torch.stack([u[:,j][mask[:,j]].std(correction=0) for j in range(4)])
        scales=torch.where(scales>1e-8,scales,torch.ones_like(scales))
        return cls(unit,means,scales)

    def log_values(self, values):
        # Signed extension permits an honest common validation comparison with
        # legacy negative predictions; positive models use ordinary log1p.
        x=values.double()/self.unit
        return x.sign()*torch.log1p(x.abs())

    def forward(self, values):
        return (self.log_values(values)-self.mean)/self.scale


def target_batch(graph, target, spec=None):
    chunks=[]
    for store in (RC[target] if spec is None else spec)[0]:
        if isinstance(store,str):
            chunks.append(graph[store].get('batch',torch.zeros(graph[store].num_nodes,dtype=torch.long,
                          device=graph[store].topology_embedding.device)))
        else:
            source,destination=graph[store].edge_index
            node=graph[store[0]]
            batch=node.get('batch',torch.zeros(node.num_nodes,dtype=torch.long,device=source.device))
            dst=graph[store[2]].get('batch',torch.zeros(graph[store[2]].num_nodes,dtype=torch.long,device=source.device))
            assert torch.equal(batch[source],dst[destination]), 'Cross-circuit virtual edge'
            chunks.append(batch[source])
    return torch.cat(chunks)
