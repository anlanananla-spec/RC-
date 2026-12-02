"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import hashlib


import logging


import os


from pathlib import Path


import statistics


import time


import torch


from torch import nn


from torch_geometric.loader import DataLoader


from networks.cg_model import FrozenGeometryCg


from networks.edge_rc_model import FrozenGeometryEdgeRC


from dataset import NODE_GEOMETRY, PIN_RES, PORT_RES, read_graph


from networks.label_fusion_model import VARIANTS, LOSSES, LabelFusionHead, fit_calibration, variance_floor, training_loss, evaluate


from loss import TargetScaler


from networks.mean_rc_model import SelectedLogTransform, project_graphs


from networks.pinpin_rc_model import pinpin_graphs


from networks.train_cg import strict_verify


from networks.train_geometry import digest, save_json, test_cases


from networks.train_robust_rc import write_csv


from networks.train_staged_rc import read_json, seed_all, cpu_state, heartbeat, check_split, reff_diagnostics


PHASES=('01_pinpin_baseline','02_cg_cc_baselines','03_label_fusion','04_r2_losses','05_seed_repeats')


def model_hash(module):
    result=hashlib.sha256()
    for name,value in module.state_dict().items():
        result.update(name.encode()); result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def resolve_config(root,task):
    variant=task.get('variant'); loss=task.get('loss_kind','log_huber'); choice_source=None
    if task['batch']==PHASES[3] or (task['batch']==PHASES[4] and task['slot']=='selected'):
        path=root/('fusion_choices.json' if task['batch']==PHASES[3] else 'final_choices.json')
        record=read_json(path)[task['target']+'/'+task['family']]['chosen']
        assert digest(Path(record['selection_path']))==record['selection_sha256']
        variant=record['variant']
        if task['batch']==PHASES[4]: loss=record['loss_kind']
        choice_source={'file':str(path),'sha256':digest(path),'record':record}
    assert variant in VARIANTS and loss in LOSSES
    return variant,loss,choice_source


def calibration_from_train(root,graphs,ids,stage1):
    manifest=read_json(root/'manifest.json'); mean,scale=stage1['scaler']['net_geometry']
    predictions=[]; labels=[]; masks=[]
    for case in ids:
        entry=manifest[case]; path=Path(entry['path'])
        assert digest(path)==entry['sha256']
        raw=read_graph(path,targets=NODE_GEOMETRY)
        assert raw['net'].num_nodes==graphs[case]['net'].num_nodes
        valid=raw['net'].geometry_y_mask
        truth=(torch.where(valid,raw['net'].geometry_y.double(),mean)-mean)/scale
        predictions.append(graphs[case]['net'].predicted_geometry)
        labels.append(truth); masks.append(valid)
    return fit_calibration(torch.cat(predictions),torch.cat(labels),torch.cat(masks))


def worker(root,index,gpu):
    torch.set_num_threads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu) and torch.cuda.is_available()
    task=read_json(root/'tasks.json')[index]; protocol=read_json(root/'protocol.json')
    job=root/task['directory']; job.mkdir(parents=True,exist_ok=True)
    run=job/'run'; run.mkdir(exist_ok=False)
    target,family,seed=task['target'],task['family'],task['seed']
    variant,loss_kind,choice_source=resolve_config(root,task)
    heartbeat(job,'loading',gpu=gpu)
    entry=read_json(root/'inputs.json')[target+'/'+family]
    for key in ('cache','checkpoint','split'): assert digest(Path(entry[key]))==entry[key+'_sha256']
    old=torch.load(entry['checkpoint'],map_location='cpu',weights_only=False)
    split=read_json(Path(entry['split']))
    assert old['split']==split
    assert old['stage1']['split']==({s:ids[:2] for s,ids in split.items()} if protocol['smoke'] else split)
    manifest=read_json(root/'manifest.json'); check_split(split,family,manifest)
    cached=torch.load(entry['cache'],map_location='cpu',weights_only=False)
    assert set(cached)==set(sum(split.values(),[]))==set(manifest)
    if protocol['smoke']:
        split={s:ids[:2] for s,ids in split.items()}
        cached={c:cached[c] for c in sum(split.values(),[])}
    save_json(run/'split.json',split)
    if target=='Reff':
        audit=[{'case':c,'partition':s,'kept_pin_pin_mean':int(cached[c][PIN_RES].edge_label_mask[:,0].sum()),
                'excluded_port_pin_mean':int(cached[c][PORT_RES].edge_label_mask[:,0].sum())} for s,ids in split.items() for c in ids]
        write_csv(run/'target_scope_audit.csv',audit)
        cached=pinpin_graphs(cached)
    graphs=project_graphs(cached,target,1); del cached
    assert all('geometry_y' not in g['net'] for g in graphs.values())
    calibration=calibration_from_train(root,graphs,split['train'],old['stage1']) if variant=='calibrated_gated' else None
    train_graphs=[graphs[c] for c in split['train']]
    transform=SelectedLogTransform.fit(train_graphs,target,1)
    seed_all(seed)
    frozen=FrozenGeometryCg(old['stage1']) if target=='Cg' else FrozenGeometryEdgeRC(old['stage1'],target)
    model=LabelFusionHead(target,variant,transform,frozen.head,calibration); del frozen
    assert target!='Reff' or (model.spec[0]==(PIN_RES,) and not any('port' in n for n,_ in model.named_parameters()))
    common=model_hash(model.core)
    scaler=TargetScaler.fit(train_graphs,{target:model.spec})
    physical_scale=float(scaler.stats[target][1][0])
    floor=variance_floor(train_graphs,model.spec,physical_scale)
    config=dict(task,variant=variant,loss_kind=loss_kind,choice_source=choice_source,
                reff_scope='pin_pin' if target=='Reff' else None,physical_scale=physical_scale,
                relative_mse_variance_floor=floor,fit_cases=split['train'],stage1='frozen context_jk seed42',
                input=entry,common_initial_sha256=common,selection='validation mean per-circuit R2; MAE tie break',
                prediction_stores=list(model.spec[0]),trainable_parameters=sum(p.numel() for p in model.parameters()))
    save_json(run/'model_config.json',config)
    save_json(run/'calibration.json',{'fit_cases':split['train'] if calibration is not None else [],
              'ridge_toward_identity':.1,'slope':model.calibration_slope.tolist(),'intercept':model.calibration_intercept.tolist(),
              'valid_training_labels_only':True,'no_true_geometry_at_inference':True})
    save_json(run/'transform.json',{k:v.tolist() for k,v in transform.state_dict().items()})
    logger=logging.getLogger(str(run)); logger.setLevel(logging.INFO); logger.propagate=False
    handler=logging.FileHandler(run/'train.log'); handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s')); logger.addHandler(handler)
    logger.info('%s %s %s | physical GPU%d | seed%d | independent task | Reff pin-pin only',target,variant,loss_kind,gpu,seed)
    logger.info('train=%d val=%d test=%d | select mean per-circuit validation R2',*(len(split[s]) for s in ('train','val','test')))
    device=torch.device('cuda:0'); model.to(device)
    loaders={s:DataLoader([graphs[c] for c in split[s]],batch_size=32,shuffle=s=='train',num_workers=0,
                          generator=torch.Generator().manual_seed(seed+2718)) for s in ('train','val')}
    optim=torch.optim.Adam(model.parameters(),lr=2e-4); sched=torch.optim.lr_scheduler.StepLR(optim,40,gamma=.5)
    seed_all(seed); best=None; best_epoch=-1; history=[]; started=time.time()
    for epoch in range(protocol['epochs']):
        model.train(); losses=[]
        for g in loaders['train']:
            g=g.to(device); optim.zero_grad(set_to_none=True)
            loss=training_loss(model,g,loss_kind,physical_scale,floor)
            assert torch.isfinite(loss)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); optim.step()
            losses.append(loss.item())
        val=evaluate(model,loaders['val'],device,physical_scale)
        history.append(dict(epoch=epoch,train_loss=statistics.mean(losses),**{'val_'+k:v for k,v in val.items()}))
        if best is None or (val['r2'],-val['mae'])>(best['r2'],-best['mae']):
            best,best_epoch=val,epoch
            torch.save({'model':cpu_state(model),'config':config,'stage1':old['stage1'],'scaler':scaler.stats,
                        'epoch':epoch,'validation':val,'split':split},run/'best_rc.pt')
        sched.step()
        logger.info('Epoch %d | loss %.7g | val R2 %.8g MAE %.8g RMSE %.8g N_R2=%d',epoch,losses[-1],val['r2'],val['mae'],val['rmse'],val['n_case_r2'])
        heartbeat(job,'training',gpu=gpu,epoch=epoch+1,epochs=protocol['epochs'],val_r2=val['r2'],best_val_r2=best['r2'])
    saved=torch.load(run/'best_rc.pt',map_location='cpu',weights_only=False); model.load_state_dict(saved['model'])
    selected={'variant':variant,'loss_kind':loss_kind,'seed':seed,'best_epoch':best_epoch,'validation':best,
              'common_initial_sha256':common,'target':target,'family':family}
    # This file has no test scores. Adaptive later batches ONLY read this file.
    save_json(run/'selection.json',selected)
    write_csv(run/'history.csv',history)
    heartbeat(job,'independent_test_verification',gpu=gpu)
    report=test_cases(model,split['test'],graphs,scaler.to(device),device,run,logger,specs={target:model.spec},physical_predictions=True,per_column_log=True)
    verification=strict_verify(run,target)
    if target=='Reff': reff_diagnostics(run,graphs,split)
    report.update(selection=selected,seconds=time.time()-started,config=config)
    save_json(run/'evaluation.json',report)
    for key in ('cache','checkpoint','split'): assert digest(Path(entry[key]))==entry[key+'_sha256']
    if choice_source: assert digest(Path(choice_source['file']))==choice_source['sha256']
    files={str(p.relative_to(job)):digest(p) for p in run.iterdir() if p.suffix in ('.csv','.json')}
    save_json(job/'verified.json',{'outputs_sha256':files,'independent_metrics_verified':True,**verification})
    save_json(job/'status.json',{'stage':'complete','gpu':gpu,'pid':os.getpid(),'updated_at':time.time()})
    logger.removeHandler(handler); handler.close()
