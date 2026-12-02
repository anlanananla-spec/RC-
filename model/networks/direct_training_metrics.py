"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import statistics


import torch


from torch.nn import functional as F


from dataset import task_targets


from networks.common_log_metrics import log_values


from networks.label_fusion_model import case_statistics


from networks.mean_rc_model import case_error


def target_batch(graph, spec):
    chunks=[]
    for store in spec[0]:
        if isinstance(store,str):
            node=graph[store]
            chunks.append(node.get('batch',torch.zeros(node.num_nodes,dtype=torch.long,device=node[spec[1]].device)))
        else:
            src,dst=graph[store].edge_index
            a,b=graph[store[0]],graph[store[2]]
            ba=a.get('batch',torch.zeros(a.num_nodes,dtype=torch.long,device=src.device))
            bb=b.get('batch',torch.zeros(b.num_nodes,dtype=torch.long,device=src.device))
            assert torch.equal(ba[src],bb[dst]),'Cross-circuit virtual edge'
            chunks.append(ba[src])
    return torch.cat(chunks)


def training_loss(model,graph,kind,physical_scale,floor):
    assert kind=='log_relative_mse_1'
    y,mask=task_targets(graph,model.spec); safe=torch.where(mask,y,0)
    logp=model.log_prediction(graph)
    error=F.smooth_l1_loss((logp-model.transform.mean)/model.transform.scale,
                          model.transform(safe),reduction='none')
    batch=target_batch(graph,model.spec)
    n=graph.num_graphs if hasattr(graph,'num_graphs') else 1
    case_log,valid=case_error(error,mask,batch,n)
    physical=model.transform.unit*torch.expm1(logp)
    stats=case_statistics(safe/physical_scale,physical/physical_scale,mask,batch,n)
    return (case_log+stats['mse']/stats['variance'].clamp_min(floor))[valid].mean()


@torch.no_grad()
def evaluate_log(model,loader,device,physical_scale):
    model.eval(); chunks={k:[] for k in ('mae','mse','rmse','r2')}; present=0
    for graph in loader:
        graph=graph.to(device)
        y,mask=task_targets(graph,model.spec); pred=model(graph)[model.target]
        assert torch.isfinite(pred).all()
        stats=case_statistics(log_values(torch.where(mask,y,0),model.target),
                              log_values(pred,model.target),mask,
                              target_batch(graph,model.spec),graph.num_graphs)
        valid=stats['count']>0; present+=int(valid.sum())
        for key in chunks:
            choose=stats['r2_valid'] if key=='r2' else valid
            chunks[key].extend(stats[key][choose].cpu().tolist())
    assert present and chunks['r2']
    result={k:statistics.fmean(v) for k,v in chunks.items()}
    result.update(n_case=present,n_case_r2=len(chunks['r2']))
    assert all(torch.isfinite(torch.tensor(v)) for v in result.values())
    return result
