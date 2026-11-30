"""Reproduce the supplied pre-modification batch implementation, with documented bug fixes.
No simenv rollouts, no online pending queues, no new reward or network mechanisms.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .psnet import PSNet
from .handler import Handler
from .actor import Greedy, Sampling
from simenv.instances import select_instances

FORMAT = 'psnet-supplied-original-batch-v1'
PROTOCOL = 'Whole batch visible; one unit-capacity edge server; unconstrained parallel cloud; supplied handler formulas. Not the common online benchmark.'

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_tasks(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 6 or len(a) < 1:
        raise ValueError('Expected nonempty N x 6 [cpu,io,bandwidth,ram,timestamp,duration]')
    if not np.isfinite(a).all() or np.any(a < 0) or np.any(a[:, :4] > 1):
        raise ValueError('Original handler requires finite nonnegative features and each resource demand <= 1. No clipping or silent task filtering.')
    if np.any(a[:, 5] <= 0):
        raise ValueError('Durations must be positive')
    return a

def preprocess(raw):
    # Exactly the supplied data.py transformation; no time_scale normalization.
    a = validate_tasks(raw).copy()
    a[:, 4] = np.abs(a[:, 4] - a[-1, 4])
    return a.astype(np.float32)

def load_split(manifest, dataset, split, instance_task_n=None):
    rows = select_instances(manifest, split, [dataset], task_n=instance_task_n)
    for _, a, meta in rows:
        validate_tasks(a)
        if not meta.get('source_ids') or len(meta['source_ids']) != len(a):
            raise ValueError('source_ids required for split leakage checks')
    return rows

def check_splits(train, val):
    t={str(i) for _, _, m in train for i in m['source_ids']}
    v={str(i) for _, _, m in val for i in m['source_ids']}
    if t & v:
        raise ValueError('Training and validation source IDs overlap')

def training_batch(rows, task_n, batch, rng):
    result=[]; windows=[]
    for _ in range(batch):
        idx=rng.randrange(len(rows)); path, raw, _=rows[idx]
        start=rng.randrange(len(raw)-task_n+1)
        result.append(preprocess(raw[start:start+task_n]))
        windows.append({'source':str(path),'start':start,'count':task_n})
    return np.stack(result), windows

def validation_windows(rows, task_n, limit):
    result=[]
    for p,a,m in rows:
        for start in range(0,len(a)-task_n+1,task_n):
            result.append((str(p),start,preprocess(a[start:start+task_n])))
            if limit and len(result)>=limit:return result
    if not result:raise ValueError('No full validation windows of requested task_n')
    return result

def config(task_n=100, batch=128, decode='sampling', delay=100., lr=1e-4):
    return SimpleNamespace(task_n=task_n,batch=batch,embed=128,hidden=128,
        init_min=-.08,init_max=.08,clip_logits=10,softmax_T=1.,n_glimpse=1,
        n_process=3,decode_type=decode,delay=delay,lr=lr,lr_decay=.96,lr_decay_step=500)

def set_decode(model, decode):
    for a in [model.act_net_1,model.act_net_2]:
        a.task_selecter = Sampling() if decode=='sampling' else Greedy()

def infer(model,cfg,tasks,device='cpu'):
    a=validate_tasks(tasks).astype(np.float32);x=torch.as_tensor(a,device=device).unsqueeze(0)
    with torch.no_grad():
        p1,_=model.act_net_1(x,device);p2,_=model.act_net_2(x,device)
    q1=p1.cpu().tolist()[0];q2=p2.cpu().tolist()[0]
    if sorted(q1)!=list(range(len(a))) or sorted(q2)!=list(range(len(a))):
        raise RuntimeError('Output is not a complete permutation')
    h=Handler(cfg)
    order=h.score_handler([q1],[q2])[0]
    ranks1=np.argsort(q1);ranks2=np.argsort(q2)
    edge=[i for i in order if ranks1[i]<=ranks2[i]]
    cloud=[i for i in order if ranks1[i]>ranks2[i]]
    e=a[edge].reshape(-1,6);c=a[cloud].reshape(-1,6)
    running,waiting=h.get_reward(e,c)
    if not np.isfinite([running,waiting]).all():raise RuntimeError('Nonfinite objective')
    trace=dict(actor1_permutation=q1,actor2_permutation=q2,final_order=order,
        edge_indices=edge,cloud_indices=cloud,task_count=len(a),
        original_running_time=float(running),original_waiting_cost=float(waiting))
    return e,c,trace

def evaluate(model,cfg,windows,device,decode,seed):
    # Validation cannot advance the training random number streams.
    cpu_state=torch.get_rng_state();gpu_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        set_decode(model,decode)
        result=[]
        for source,start,a in windows:
            trace=infer(model,cfg,a,device)[2]
            result.append(dict(source=source,start=start,**trace))
        return dict(decode=decode,seed=seed,windows=result,
            mean_original_running_time=float(np.mean([r['original_running_time'] for r in result])),
            mean_original_waiting_cost=float(np.mean([r['original_waiting_cost'] for r in result])))
    finally:
        torch.set_rng_state(cpu_state)
        if gpu_states is not None:torch.cuda.set_rng_state_all(gpu_states)
        set_decode(model,'sampling')

def save_checkpoint(model,cfg,path,dataset,metadata):
    payload=dict(format=FORMAT,dataset=dataset,config=vars(cfg),metadata=metadata,
        actor=model.act_net_1.state_dict(),actor2=model.act_net_2.state_dict(),
        critic=model.cri_net_1.state_dict(),critic2=model.cri_net_2.state_dict(),
        lr=float(model.act_optim_1.param_groups[0]['lr']))
    torch.save(payload,path)

def load_checkpoint(path,device='cpu'):
    p=torch.load(path,map_location=device,weights_only=True)
    if p.get('format') != FORMAT:
        raise ValueError('Not a reproduction-v1 checkpoint. Old .ckpt provenance and pilot .pt semantics are not accepted automatically.')
    cfg=SimpleNamespace(**p['config'])
    model=PSNet(cfg,p,torch.device(device))
    set_decode(model,cfg.decode_type)
    return model,cfg,p

def update(model,cfg,raw,device):
    x=torch.as_tensor(raw,device=device)
    p1,ll1=model.act_net_1(x,device);p2,ll2=model.act_net_2(x,device)
    h=Handler(cfg)
    seq=h.score_handler(p1.detach().cpu(),p2.detach().cpu())
    edge,cloud=h.decision_handler(x.detach().cpu().tolist(),seq,p1.detach().cpu().tolist(),p2.detach().cpu().tolist())
    running,waiting=h.objective_handler(edge,cloud)
    costs=[waiting.to(device),running.to(device)]  # Original notebook mapping.
    critics=[model.cri_net_1,model.cri_net_2];actors=[model.act_net_1,model.act_net_2]
    copts=[model.cri_optim_1,model.cri_optim_2];aopts=[model.act_optim_1,model.act_optim_2]
    cs=[model.cri_lr_scheduler_1,model.cri_lr_scheduler_2];acs=[model.act_lr_scheduler_1,model.act_lr_scheduler_2]
    predictions=[];stats=[]
    for j in range(2):
        pred=critics[j](x).reshape(-1);predictions.append(pred.detach())
        loss=model.mse_loss(pred,costs[j].detach())
        before=[p.detach().clone() for p in critics[j].parameters()]
        copts[j].zero_grad();loss.backward()
        g=torch.nn.utils.clip_grad_norm_(critics[j].parameters(),1.)
        if not torch.isfinite(g) or not torch.isfinite(loss):raise RuntimeError('Nonfinite critic update')
        copts[j].step();cs[j].step()  # Fix: critic 2 updates optimizer/scheduler 2.
        delta=sum(float(((p.detach()-b)**2).sum()) for p,b in zip(critics[j].parameters(),before))**.5
        stats.append(dict(critic_loss=float(loss.detach()),critic_gradient_norm=float(g),critic_parameter_delta_l2=delta))
    for j,ll in enumerate([ll1,ll2]):
        loss=((costs[j].detach()-predictions[j])*ll).mean()
        before=[p.detach().clone() for p in actors[j].parameters()]
        aopts[j].zero_grad();loss.backward()
        g=torch.nn.utils.clip_grad_norm_(actors[j].parameters(),1.)
        if not torch.isfinite(g) or not torch.isfinite(loss):raise RuntimeError('Nonfinite actor update')
        aopts[j].step();acs[j].step()
        delta=sum(float(((p.detach()-b)**2).sum()) for p,b in zip(actors[j].parameters(),before))**.5
        stats[j].update(actor_loss=float(loss.detach()),actor_gradient_norm=float(g),actor_parameter_delta_l2=delta)
    return dict(original_running_time=float(running.mean()),original_waiting_cost=float(waiting.mean()),updates=stats)

def common_parser(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--manifest',required=True);p.add_argument('--dataset',required=True)
    p.add_argument('--instance-task-n',type=int,default=500,help='Select source instances of this size')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--out',required=True)
    return p

def train_main():
    p=common_parser('Reproduce supplied original-batch PSNET. Fresh initialization only; not online training.')
    p.add_argument('--task-n',type=int,default=100,help='Whole sequence length per sample, original default 100')
    p.add_argument('--batch',type=int,default=2,help='Smoke default 2; original source default 128')
    p.add_argument('--steps',type=int,default=2,help='Smoke default 2; original source default 10000')
    p.add_argument('--delay',type=float,default=100.);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--validation-windows',type=int,default=2,help='Fixed disjoint windows; 0 selects all full windows')
    p.add_argument('--decode',choices=['sampling','greedy'],default='sampling',help='Evaluation only; source default sampling')
    args=p.parse_args()
    if min(args.task_n,args.batch,args.steps,args.threads)<1 or args.validation_windows<0 or args.delay<0 or args.lr<=0:
        p.error('Invalid positive/count parameters')
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable; use --device cpu')
    train=load_split(args.manifest,args.dataset,'train',args.instance_task_n)
    val=load_split(args.manifest,args.dataset,'validation',args.instance_task_n);check_splits(train,val)
    if any(len(a)<args.task_n for _,a,_ in train):p.error('task-n exceeds source instance length')
    windows=validation_windows(val,args.task_n,args.validation_windows)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    cfg=config(args.task_n,args.batch,args.decode,args.delay,args.lr)
    model=PSNet(cfg,None,torch.device(args.device));set_decode(model,'sampling')
    rng=random.Random(args.seed)
    start=time.perf_counter()
    report=dict(status='running',scope='supplied-code reproduction smoke/verification, not formal freeze',protocol=PROTOCOL,
        arguments=vars(args),config=vars(cfg),manifest_sha256=digest(args.manifest),
        train_sources=[dict(path=str(p),sha256=digest(p)) for p,_,_ in train],
        validation_sources=[dict(path=str(p),sha256=digest(p)) for p,_,_ in val],
        preprocessing='six original features; abs(timestamp - last_timestamp); no time scaling',
        sampling='uniform source instance, uniform contiguous window, with replacement; fixed split files, not original SQL sampler',
        formal_experiment_ready=False,history=[])
    write_json(out/'reproduction_report.json',report)
    try:
        report['initial_validation']=evaluate(model,cfg,windows,args.device,args.decode,args.seed+1000)
        for step in range(1,args.steps+1):
            a,used=training_batch(train,args.task_n,args.batch,rng)
            row=update(model,cfg,a,args.device);row.update(step=step,sampled_windows=used)
            report['history'].append(row)
            print('step %d/%d, running=%.4f, waiting_cost=%.4f' % (step,args.steps,row['original_running_time'],row['original_waiting_cost']),flush=True)
        report['final_validation']=evaluate(model,cfg,windows,args.device,args.decode,args.seed+1000)
        checkpoint=out/'psnet.ckpt'
        save_checkpoint(model,cfg,checkpoint,args.dataset,dict(steps=args.steps,seed=args.seed,formal_experiment_ready=False,protocol=PROTOCOL))
        reloaded,rcfg,_=load_checkpoint(checkpoint,args.device)
        replay=evaluate(reloaded,rcfg,windows,args.device,args.decode,args.seed+1000)
        report['checkpoint_reload_exact']=replay==report['final_validation']
        if not report['checkpoint_reload_exact']:raise RuntimeError('Checkpoint replay mismatch')
        report.update(status='passed',checkpoint=str(checkpoint.resolve()),elapsed_seconds=time.perf_counter()-start,
                      checkpoint_sha256=digest(checkpoint))
    except Exception as exc:
        report.update(status='failed',error=str(exc));raise
    finally:
        write_json(out/'reproduction_report.json',report)
    print('Saved:',out/'reproduction_report.json',flush=True)

def run_main():
    p=common_parser('Whole-batch inference with supplied original handler; not a common-online performance result.')
    p.add_argument('--checkpoint',required=True);p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--task-n',type=int,default=100,help='Whole-batch window size; use 500 for a full N500 static batch')
    p.add_argument('--windows',type=int,default=2,help='0 means every full nonoverlapping window')
    p.add_argument('--decode',choices=['sampling','greedy'],default=None)
    args=p.parse_args()
    if args.task_n<1 or args.windows<0 or args.threads<1:p.error('Invalid counts')
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    model,cfg,payload=load_checkpoint(args.checkpoint,args.device)
    if payload['dataset']!=args.dataset:p.error('Checkpoint dataset mismatch')
    rows=load_split(args.manifest,args.dataset,args.split,args.instance_task_n)
    windows=validation_windows(rows,args.task_n,args.windows)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    result=evaluate(model,cfg,windows,args.device,args.decode or cfg.decode_type,args.seed)
    write_json(out/'inference_report.json',dict(status='passed',protocol=PROTOCOL,arguments=vars(args),
        checkpoint_sha256=digest(args.checkpoint),checkpoint_metadata=payload['metadata'],results=result,
        formal_experiment_ready=False))
    print('Saved:',out/'inference_report.json')
