"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import math


import torch


from torch import nn


from torch.nn import functional as F


from dataset import CAP, PIN_RES, task_targets


from networks.mean_rc_model import MeanRCHead, case_error


from networks.pinpin_rc_model import PinPinRCHead


from networks.robust_rc_model import target_batch


from layer import mlp, symmetric_pair


VARIANTS=('baseline','late_residual','gated_residual','calibrated_gated','noisy_gated')


LOSSES=('log_huber','log_physical_mse_01','log_relative_mse_01','log_relative_mse_1')


def fit_calibration(predicted, truth, mask, ridge=.1):
    """Seven train-only ridge affine fits, shrunk toward identity, not new labels."""
    slopes=[]; intercepts=[]
    for j in range(9):
        valid=mask[:,j]
        x=predicted[:,j][valid].double(); y=truth[:,j][valid].double()
        assert len(x) and torch.isfinite(x).all() and torch.isfinite(y).all()
        xc,yc=x-x.mean(),y-y.mean()
        slope=((xc*yc).mean()+ridge)/(xc.square().mean()+ridge)
        slopes.append(slope); intercepts.append(y.mean()-slope*x.mean())
    return torch.stack(slopes).float(),torch.stack(intercepts).float()


def geometry_pairs(graph,target):
    geometry=graph['net'].predicted_geometry
    if target=='Cg': return geometry
    if target=='Cc':
        a,b=graph[CAP].edge_index
        return symmetric_pair(geometry[a],geometry[b])
    source,destination=graph[('net','connected_by','pin')].edge_index
    count=torch.bincount(destination,minlength=graph['pin'].num_nodes)
    a,b=graph[PIN_RES].edge_index
    assert (count<=1).all() and (count[a]==1).all() and (count[b]==1).all()
    parent=geometry.new_zeros((graph['pin'].num_nodes,9))
    parent.index_add_(0,destination,geometry[source])
    return symmetric_pair(parent[a],parent[b])


class LabelFusionHead(nn.Module):
    def __init__(self,target,variant,transform,base=None,calibration=None):
        super().__init__()
        assert variant in VARIANTS
        self.target,self.variant=target,variant
        self.core=(PinPinRCHead('mean_only',transform,base) if target=='Reff' else
                   MeanRCHead(target,'mean_only',transform,base))
        self.core.initialize_output()
        self.spec=self.core.spec
        self.register_buffer('calibration_slope',torch.ones(9) if calibration is None else calibration[0])
        self.register_buffer('calibration_intercept',torch.zeros(9) if calibration is None else calibration[1])
        if variant!='baseline':
            extra=9 if target=='Cg' else 27
            self.label_residual=mlp(extra,64,1,.1)
            nn.init.zeros_(self.label_residual[-1].weight)
            nn.init.zeros_(self.label_residual[-1].bias)
            if variant!='late_residual':
                self.fusion_gate=nn.Linear(extra+(384 if target=='Reff' else 128),1)
                nn.init.zeros_(self.fusion_gate.weight); nn.init.zeros_(self.fusion_gate.bias)

    @property
    def transform(self): return self.core.transform

    def log_prediction(self,graph):
        if self.variant=='baseline': return self.core.log_prediction(graph)
        if self.variant=='calibrated_gated' or (self.variant=='noisy_gated' and self.training):
            graph=graph.clone()
            geo=graph['net'].predicted_geometry
            if self.variant=='calibrated_gated':
                geo=geo*self.calibration_slope+self.calibration_intercept
            else:
                # Drop whole label channels per circuit, not across batch boundaries.
                n=graph.num_graphs if hasattr(graph,'num_graphs') else 1
                batch=graph['net'].get('batch',torch.zeros(len(geo),dtype=torch.long,device=geo.device))
                keep=(torch.rand((n,9),device=geo.device)>=.15).to(geo.dtype)
                geo=(geo+.05*torch.randn_like(geo))*keep[batch]
            graph['net'].predicted_geometry=geo
        if self.target=='Reff':
            features=self.core.features(graph); head=self.core.base.output_head
        elif self.target=='Cg':
            features=self.core.base.features(graph['net'].topology_embedding,graph['net'].predicted_geometry)
            head=self.core.base.cg
        else:
            features=self.core.base.features(graph); head=self.core.base.output_head
        geo=geometry_pairs(graph,self.target)
        residual=self.label_residual(geo)
        if self.variant!='late_residual':
            residual=residual*self.fusion_gate(torch.cat((features,geo),dim=1)).sigmoid()
        return F.softplus((head(features)+residual).double())

    def forward(self,graph):
        return {self.target:self.transform.unit*torch.expm1(self.log_prediction(graph))}


def case_statistics(y,pred,mask,batch,n_graphs):
    """Stable centered moments. Inputs [targets,1]; no arbitrary R2 denominator epsilon."""
    y,pred=y[:,0].double(),pred[:,0].double(); mask=mask[:,0]
    count=y.new_zeros(n_graphs).index_add_(0,batch,mask.double())
    mean=y.new_zeros(n_graphs).index_add_(0,batch,torch.where(mask,y,0))/count.clamp_min(1)
    centered=torch.where(mask,y-mean[batch],0)
    variance=y.new_zeros(n_graphs).index_add_(0,batch,centered.square())/count.clamp_min(1)
    residual=torch.where(mask,pred-y,0)
    mse=y.new_zeros(n_graphs).index_add_(0,batch,residual.square())/count.clamp_min(1)
    mae=y.new_zeros(n_graphs).index_add_(0,batch,residual.abs())/count.clamp_min(1)
    r2_valid=(count>=2)&(variance>0)
    r2=torch.full_like(mse,float('nan'))
    r2[r2_valid]=1-mse[r2_valid]/variance[r2_valid]
    return dict(count=count,variance=variance,mse=mse,mae=mae,rmse=mse.sqrt(),r2=r2,r2_valid=r2_valid)


def variance_floor(graphs,spec,physical_scale):
    values=[]
    for graph in graphs:
        y,mask=task_targets(graph,spec); observed=y[:,0][mask[:,0]].double()/physical_scale
        if len(observed)>1:
            v=observed.var(correction=0)
            if v>0: values.append(v)
    return max(1e-4,float(torch.quantile(torch.stack(values),.1))) if values else 1e-4


def training_loss(model,graph,kind,physical_scale,floor):
    assert kind in LOSSES
    y,mask=task_targets(graph,model.spec)
    safe=torch.where(mask,y,0)
    logp=model.log_prediction(graph)
    standard=(logp-model.transform.mean)/model.transform.scale
    error=F.smooth_l1_loss(standard,model.transform(safe),reduction='none')
    batch=target_batch(graph,model.target,model.spec)
    n=graph.num_graphs if hasattr(graph,'num_graphs') else 1
    case_log,valid=case_error(error,mask,batch,n)
    if kind=='log_huber': return case_log[valid].mean()
    physical=model.transform.unit*torch.expm1(logp)
    stats=case_statistics(safe/physical_scale,physical/physical_scale,mask,batch,n)
    penalty=stats['mse']
    if 'relative' in kind: penalty=penalty/stats['variance'].clamp_min(floor)
    coefficient=1. if kind=='log_relative_mse_1' else .1
    return (case_log+coefficient*penalty)[valid].mean()


@torch.no_grad()
def evaluate(model,loader,device,physical_scale):
    model.eval(); chunks={k:[] for k in ('mae','mse','rmse','r2')}; present=0
    for graph in loader:
        graph=graph.to(device)
        y,mask=task_targets(graph,model.spec); pred=model(graph)[model.target]
        assert torch.isfinite(pred).all()
        stats=case_statistics(torch.where(mask,y,0)/physical_scale,pred/physical_scale,mask,
                              target_batch(graph,model.target,model.spec),graph.num_graphs)
        valid=stats['count']>0; present+=int(valid.sum())
        for key in chunks:
            selected=stats['r2_valid'] if key=='r2' else valid
            chunks[key].extend(stats[key][selected].cpu().tolist())
    assert present and chunks['r2'],'No defined validation R2; do not silently change selection criterion'
    result={k:sum(v)/len(v) for k,v in chunks.items()}
    for k in ('mae','rmse'): result[k]*=physical_scale
    result['mse']*=physical_scale**2
    result.update(n_case=present,n_case_r2=len(chunks['r2']))
    assert all(math.isfinite(result[k]) for k in chunks)
    return result
