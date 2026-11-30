"""Shared online neural inference used by training AND benchmark.
Legacy weights are deliberately rejected: feature/execution semantics changed.
"""
from types import SimpleNamespace
import numpy as np
import torch
from .config import VERSION
from .networks import CooperativeGATActor,ValueNet

FEATURE_VERSION='arrived-only-v1'

def gat_features(obs,r,usage=None):
    u=obs['usage'] if usage is None else usage;c=obs['capacity'];s=obs['time_scale'];m=len(c)
    nodes=[];res=np.array(r['resources']);wait=max(0,obs['time']-r['arrival'])/s;dur=r['duration']/s
    nodes.append([1,0,0,*res,wait,dur,0,0,0,0,0,0,0])
    for i in range(m):
        util=u[i]/c[i]
        nodes.append([0,1,0,*util,float(np.all(obs['valid'][i])),obs['speeds'][i],*res,wait,dur,i/max(m-1,1)])
    nodes.append([0,0,1,0,0,0,0,float(obs['cloud_enabled']),obs['cloud_speed'],obs['network_delay']/s,
                  (obs['cloud_busy'] or 0)/obs['cloud_slots'],(obs['cloud_queue'] or 0)/obs['cloud_slots'],0,wait,dur,1])
    return np.array(nodes,dtype=np.float32)

class GATPolicy:
    def __init__(self,config,hidden=96,heads=4,device='cpu',training=False):
        self.cfg=config;self.device=torch.device(device);self.actor=CooperativeGATActor(16,hidden,heads).to(self.device)
        # Dropout off for on-policy old/new log-prob consistency; gradients remain enabled during optimization.
        self.actor.eval();self.training=training;self.trace=[];self.arch=dict(hidden=hidden,heads=heads)
    def decide(self,obs):
        usage=obs['usage'].copy();actions=[]
        for r in sorted(obs['pending'],key=lambda r:(r['arrival'],r['id'])):
            feat=gat_features(obs,r,usage);x=torch.as_tensor(feat,device=self.device).unsqueeze(0)
            mask=np.r_[np.all(usage+r['resources']<=obs['capacity']+1e-9,axis=1),obs['cloud_enabled']]
            if not mask.any():actions.append((r['id'],None));continue
            with torch.no_grad():
                logits=self.actor(x).squeeze(0);mt=torch.as_tensor(mask,device=self.device)
                dist=torch.distributions.Categorical(logits=logits.masked_fill(~mt,-1e9))
                a=dist.sample() if self.training else torch.argmax(dist.logits)
                old_logp=float(dist.log_prob(a));a=int(a)
            if self.training:self.trace.append((feat,mask,a,old_logp))
            target='cloud' if a==len(usage) else a
            if target!='cloud':usage[target]+=r['resources']
            actions.append((r['id'],target))
        return actions

class PSNETPolicy:
    def __init__(self,config,hidden=128,device='cpu',training=False):
        raise RuntimeError("PSNET online adaptation retired. Use run_psnet_reproduction.py and train/psnet_edgecloud/train_reproduction.py; original batch PSNET is not an online policy.")
        from algorithms.psnet.actor import ActorNet
        from algorithms.psnet.critic import CriticNet
        self.cfg=config;self.device=torch.device(device);self.training=training;self.trace=[];self.arch=dict(hidden=hidden)
        cfg=SimpleNamespace(input_dim=6,embed=hidden,hidden=hidden,init_min=-.08,init_max=.08,clip_logits=10.,softmax_T=1.,n_glimpse=1,n_process=3,decode_type='sampling' if training else 'greedy')
        self.actors=[ActorNet(cfg).to(self.device) for _ in range(2)]
        self.critics=[CriticNet(cfg).to(self.device) for _ in range(2)]
        for model in self.actors+self.critics:model.eval()
    def decide(self,obs):
        tasks=sorted(obs['pending'],key=lambda r:(r['arrival'],r['id']))[:32]
        raw=np.array([r['resources']+[max(0,obs['time']-r['arrival'])/obs['time_scale'],r['duration']/obs['time_scale']] for r in tasks],np.float32)
        x=torch.as_tensor(raw,device=self.device).unsqueeze(0)
        with torch.set_grad_enabled(self.training):
            outs=[a(x,self.device) for a in self.actors]
            if self.training:self.trace.append((outs[0][1],outs[1][1],self.critics[0](x),self.critics[1](x)))
        ranks=[np.argsort(o[0].detach().cpu().numpy()[0]) for o in outs]
        order=np.argsort(ranks[0]+ranks[1],kind='stable');usage=obs['usage'].copy();actions=[]
        for i in order:
            r=tasks[int(i)];valid=np.flatnonzero(np.all(usage+r['resources']<=obs['capacity']+1e-9,axis=1)).tolist()
            # Original dual-permutation edge/cloud rule, explicit common multi-server placement.
            wants_edge=ranks[0][i]<=ranks[1][i]
            if not wants_edge and obs['cloud_enabled']:target='cloud'
            elif valid:target=min(valid,key=lambda j:(float(np.mean(usage[j]/obs['capacity'][j])),j))
            elif obs['cloud_enabled'] and not np.any(np.all(np.array(r['resources'])<=obs['capacity']+1e-9,axis=1)):target='cloud'
            else:target=None
            if isinstance(target,int):usage[target]+=r['resources']
            actions.append((r['id'],target))
        return actions

def save_policy(policy,path,dataset,extra=None):
    payload=dict(format=VERSION,feature_version=FEATURE_VERSION,environment_signature=policy.cfg.signature(),
                 dataset=dataset,algorithm='gat_madrl' if isinstance(policy,GATPolicy) else 'psnet',arch=policy.arch,extra=extra or {})
    if isinstance(policy,GATPolicy):payload['actor']=policy.actor.state_dict()
    else:
        payload['actors']=[a.state_dict() for a in policy.actors];payload['critics']=[a.state_dict() for a in policy.critics]
    torch.save(payload,path)

def load_policy(name,config,checkpoint):
    if not checkpoint:raise ValueError(name+' requires a newly trained step3 checkpoint')
    p=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if p.get('format')!=VERSION or p.get('feature_version')!=FEATURE_VERSION:raise ValueError('legacy checkpoint rejected; retrain with train_step3.py')
    if p.get('algorithm')!=name or p.get('environment_signature')!=config.signature():raise ValueError('checkpoint algorithm/environment mismatch')
    cls=GATPolicy if name=='gat_madrl' else PSNETPolicy;policy=cls(config,**p['arch'])
    if name=='gat_madrl':policy.actor.load_state_dict(p['actor'])
    else:
        for a,s in zip(policy.actors,p['actors']):a.load_state_dict(s)
        for a,s in zip(policy.critics,p['critics']):a.load_state_dict(s)
    policy.checkpoint_dataset=p.get('dataset');return policy
