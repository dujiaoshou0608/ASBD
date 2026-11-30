from __future__ import annotations
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmark/edge_cloud'))
import numpy as np
import torch
from simenv import Config,Environment
from simenv.instances import select_instances
from simenv.learned import GATPolicy,save_policy,load_policy
from algorithms.psnet.online_adapter import PSNETAlignedPolicy
from algorithms.psnet import reproduction as original
FORMAT='psnet-common-online-v2'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def valid_result(r):
    m=r['metrics']
    if m['unfinished'] or m['infeasible']:raise RuntimeError('Episode did not complete all tasks')
    c=float(m['avg_response'])+float(m['makespan'])
    if not np.isfinite(c):raise RuntimeError('Nonfinite cost')
    return c
class OnlinePSNET(PSNETAlignedPolicy):
    def __init__(self,cfg,state,seed):
        super().__init__(cfg,verification_only=True,seed=seed,decode='sampling')
        if state['format']!=FORMAT or state['environment_signature']!=cfg.signature():raise ValueError('PSNET format/environment mismatch')
        self.actors[0].load_state_dict(state['actor']);self.actors[1].load_state_dict(state['actor2'])
        self.checkpoint_dataset=state['dataset']
        self.contract.update(weights='common-online-trained',formal_experiment_ready=False)
def ps_state(model,cfg,dataset,extra):
    return dict(format=FORMAT,environment_signature=cfg.signature(),dataset=dataset,config=vars(model._cfg),metadata=extra,
        actor=model.act_net_1.state_dict(),actor2=model.act_net_2.state_dict(),critic=model.cri_net_1.state_dict(),critic2=model.cri_net_2.state_dict())
def save_model(algorithm,model,cfg,dataset,path,extra):
    if algorithm=='psnet':torch.save(ps_state(model,cfg,dataset,extra),path)
    else:save_policy(model,path,dataset,extra)
def load_model(algorithm,cfg,path,seed):
    if algorithm=='psnet':return OnlinePSNET(cfg,torch.load(path,map_location='cpu',weights_only=True),seed)
    return load_policy(algorithm,cfg,path)
def _evaluate(algorithm,cfg,path,rows,seeds):
    values=[];groups={}
    for index,(source,tasks,meta) in enumerate(rows,1):
        print("  full validation %d/%d N=%d"%(index,len(rows),len(tasks)),flush=True)
        costs=[]
        for seed in (seeds if algorithm=='psnet' else seeds[:1]):
            policy=load_model(algorithm,cfg,path,seed)
            if policy.checkpoint_dataset!=meta['dataset']:raise ValueError('Dataset mismatch')
            r=Environment(tasks,cfg).run(policy);c=valid_result(r);costs.append(c)
            values.append(dict(instance=str(source),task_n=len(tasks),seed=seed,cost=c,metrics=r['metrics']))
        groups.setdefault(len(tasks),[]).append(float(np.mean(costs)))
    means={str(n):float(np.mean(x)) for n,x in groups.items()}
    return dict(score=float(np.mean(list(means.values()))),by_task_n=means,instances=values)
def sources(rows):return [dict(path=str(p),sha256=digest(p),task_n=len(a)) for p,a,_ in rows]
def splits(manifest,dataset):
    train=select_instances(manifest,'train',[dataset]);val=select_instances(manifest,'validation',[dataset])
    for rows in (train,val):
        for _,a,m in rows:
            if len(m.get('source_ids',[]))!=len(a):raise ValueError('Missing source IDs')
    original.check_splits(train,val)
    if {len(a) for _,a,_ in train}!={len(a) for _,a,_ in val}:raise ValueError('Training/validation task sizes differ')
    return train,val

def evaluate(algorithm,cfg,path,rows,seeds):
    with torch.random.fork_rng(devices=[]):
        return _evaluate(algorithm,cfg,path,rows,seeds)
