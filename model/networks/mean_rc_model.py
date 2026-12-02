"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch import nn


from torch.nn import functional as F


from networks.cg_model import CgHead


from networks.edge_rc_model import EdgeRCHead


from dataset import CAP, RC, RESISTANCE_RELATIONS, task_targets


from layer import symmetric_pair


from networks.robust_rc_model import LogTargetTransform


ARMS=('four_stats_control','mean_only','mean_direct')


def selected_spec(target, width):
    assert width in (1,4)
    stores,key,mask,columns=RC[target]
    return stores,key,mask,columns if width==4 else ('mean',)


def project_graphs(graphs,target,width):
    """Project supervision only, leaving every cached input/edge unchanged."""
    spec=selected_spec(target,width); result={}
    for case,g in graphs.items():
        c=g.clone()
        for store in spec[0]:
            c[store][spec[1]]=g[store][spec[1]][:,:width].clone()
            c[store][spec[2]]=g[store][spec[2]][:,:width].clone()
        result[case]=c
    return result


class SelectedLogTransform(LogTargetTransform):
    def __init__(self,width,unit=None,mean=None,scale=None):
        super().__init__(torch.ones(width) if unit is None else unit,
                         torch.zeros(width) if mean is None else mean,
                         torch.ones(width) if scale is None else scale)

    @classmethod
    def fit(cls,graphs,target,width):
        if width==4:
            original=LogTargetTransform.fit(graphs,target)
            return cls(4,original.unit,original.mean,original.scale)
        pairs=[task_targets(g,selected_spec(target,1)) for g in graphs]
        y=torch.cat([v for v,m in pairs]).double(); mask=torch.cat([m for v,m in pairs])
        observed=y[mask]
        assert len(observed) and torch.isfinite(observed).all() and (observed>=0).all()
        positives=observed[observed>0]
        unit=positives.median() if len(positives) else observed.new_tensor(1.)
        logs=torch.log1p(observed/unit)
        mean=logs.mean(); scale=logs.std(correction=0)
        scale=torch.where(scale>1e-8,scale,torch.ones_like(scale))
        return cls(1,unit.reshape(1),mean.reshape(1),scale.reshape(1))


def direct_features(graph,target):
    """Existing standardized predicted geometry only, without LayerNorm.

    Reff uses the parent net's aggregate geometry, NOT route/path geometry.
    Virtual edge relation concatenation exactly follows dataset.task_targets.
    """
    geo=graph['net'].predicted_geometry
    if target=='Cg': return geo
    if target=='Cc':
        left,right=graph[CAP].edge_index
        return symmetric_pair(geo[left],geo[right])
    terminals={}
    for node,relation in (('pin',('net','connected_by','pin')),('port',('net','has_port','port'))):
        src,dst=graph[relation].edge_index
        count=torch.bincount(dst,minlength=graph[node].num_nodes)
        assert (count<=1).all(),'Ambiguous parent net for terminal'
        values=geo.new_zeros((graph[node].num_nodes,9))
        values.index_add_(0,dst,geo[src])
        terminals[node]=(values,count)
    chunks=[]
    for relation in RESISTANCE_RELATIONS:
        left,right=graph[relation].edge_index
        a,ca=terminals[relation[0]]; b,cb=terminals[relation[2]]
        assert (ca[left]==1).all() and (cb[right]==1).all(),'Virtual edge endpoint missing parent net'
        chunks.append(symmetric_pair(a[left],b[right]))
    return torch.cat(chunks)


class MeanRCHead(nn.Module):
    """Physical-unit outputs. Control predicts four columns; mean arms predict ONE."""
    def __init__(self,target,arm,transform=None,base=None):
        super().__init__()
        assert arm in ARMS and target in RC
        self.target,self.arm=target,arm
        self.width=4 if arm=='four_stats_control' else 1
        self.spec=selected_spec(target,self.width)
        self.base=base if base is not None else (CgHead() if target=='Cg' else EdgeRCHead(target))
        self.transform=SelectedLogTransform(self.width) if transform is None else transform
        head=self.base.cg if target=='Cg' else self.base.output_head
        # Keep shared layers / mean row identical across arms under the same seed.
        if self.width==1:
            old=head[-1]; new=nn.Linear(old.in_features,1)
            with torch.no_grad():
                new.weight.copy_(old.weight[:1]); new.bias.copy_(old.bias[:1])
            head[-1]=new
        if arm=='mean_direct':
            extra=9 if target=='Cg' else 27
            old=head[0]; new=nn.Linear(old.in_features+extra,old.out_features)
            with torch.no_grad():
                new.weight.zero_(); new.weight[:,:old.in_features].copy_(old.weight); new.bias.copy_(old.bias)
            head[0]=new

    def initialize_output(self):
        head=self.base.cg if self.target=='Cg' else self.base.output_head
        u=self.transform.mean.clamp_min(1e-4)
        with torch.no_grad():
            head[-1].weight.mul_(.01)
            head[-1].bias.copy_((u+torch.log(-torch.expm1(-u))).to(head[-1].bias))

    def log_prediction(self,graph):
        if self.target=='Cg':
            features=self.base.features(graph['net'].topology_embedding,graph['net'].predicted_geometry)
            head=self.base.cg
        else:
            features=self.base.features(graph); head=self.base.output_head
        if self.arm=='mean_direct': features=torch.cat((features,direct_features(graph,self.target)),dim=1)
        return F.softplus(head(features).double())

    def forward(self,graph):
        return {self.target:self.transform.unit*torch.expm1(self.log_prediction(graph))}


def case_error(error,mask,batch,n_graphs):
    sums=error.new_zeros((n_graphs,error.size(1))); counts=torch.zeros_like(sums)
    sums.index_add_(0,batch,torch.where(mask,error,0)); counts.index_add_(0,batch,mask.to(error.dtype))
    present=counts>0
    values=(sums/counts.clamp_min(1)).sum(1)/present.sum(1).clamp_min(1)
    return values,present.any(1)
