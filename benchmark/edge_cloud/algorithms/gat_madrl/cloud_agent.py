"""C-MADDPG-inspired common-environment adaptation, NOT the original UAV method.
Destination agents exchange learned messages with a task coordinator. Continuous
preferences are mapped to a feasible destination by argmax. Q learns the executed
continuous latent action (including messages); no PPO/Categorical loss is used.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn

FORMAT='gat-maddpg-cloud-v2'
FEATURES='arrived-reservations-16-v2'

def mlp(d,h,o,activation=None):
    layers=[nn.Linear(d,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,o)]
    if activation is not None:layers.append(activation)
    return nn.Sequential(*layers)

class CooperativeActor(nn.Module):
    def __init__(self,hidden=64,message_dim=16,feature_dim=32):
        super().__init__();h=hidden;e=feature_dim;m=message_dim
        self.message=mlp(16,h,m,nn.Tanh())
        self.task_feature=mlp(16,h,e,nn.Tanh())
        self.agent_feature=mlp(m,h,e,nn.Tanh())
        self.attention=mlp(e*2,h,1)
        self.solution=mlp(16+e,h,1,nn.Tanh())
    def forward(self,x,mask,noise_std=0.):
        up=self.message(x[:,1:])
        if noise_std:up=(up+noise_std*torch.randn_like(up)).clamp(-1,1)
        e=torch.cat((self.task_feature(x[:,:1]),self.agent_feature(up)),1)
        n=e.shape[1]
        pair=torch.cat((e.unsqueeze(2).expand(-1,-1,n,-1),e.unsqueeze(1).expand(-1,n,-1,-1)),-1)
        attention=self.attention(pair).squeeze(-1).softmax(-1)
        context=attention@e;down=context[:,1:]
        if noise_std:down=(down+noise_std*torch.randn_like(down)).clamp(-1,1)
        score=self.solution(torch.cat((x[:,1:],down),-1)).squeeze(-1)
        if noise_std:score=(score+noise_std*torch.randn_like(score)).clamp(-1,1)
        score=score.masked_fill(~mask,0.)
        vector=torch.cat((up.flatten(1),down.flatten(1),score),1)
        chosen=score.masked_fill(~mask,-torch.inf).argmax(-1)
        return vector,chosen

class CentralQ(nn.Module):
    def __init__(self,servers,hidden=64,message_dim=16,feature_dim=32):
        super().__init__();a=servers+1
        self.net=mlp((a+1)*16+a+a*(message_dim+feature_dim+1),hidden*2,1)
    def forward(self,x,mask,action):
        return self.net(torch.cat((x.flatten(1),mask.to(x.dtype),action),1)).squeeze(-1)

def features(obs,r,usage):
    s=obs['time_scale'];res=np.asarray(r['resources'],dtype=float)
    wait=max(0.,obs['time']-r['arrival'])/s;dur=r['duration']/s
    # Coordinator contains current task and only arrived workload, no future rows.
    task=[1,0,0,*res,wait,dur,obs['time']/s,len(obs['pending'])/100.,0,0,0,0,0]
    nodes=[task]
    for j,(u,c) in enumerate(zip(usage,obs['capacity'])):
        nodes.append([0,1,0,*(u/c),float(np.all(obs['valid'][j])),obs['speeds'][j],*res,wait,dur,0])
    nodes.append([0,0,1,0,0,0,0,float(obs['cloud_enabled']),obs['cloud_speed'],obs['network_delay']/s,
                  (obs['cloud_busy'] or 0)/obs['cloud_slots'],(obs['cloud_queue'] or 0)/obs['cloud_slots'],0,wait,dur,0])
    x=np.asarray(nodes,dtype=np.float32)
    # Bounded monotone encoding; identical during train and inference.
    return x/(1+np.abs(x))

class CloudPolicy:
    def __init__(self,cfg,actor=None,arch=None,device='cpu',explore=False,noise_std=.2):
        self.cfg=cfg;self.device=torch.device(device)
        self.arch=arch or dict(hidden=64,message_dim=16,feature_dim=32)
        self.actor=(actor if actor is not None else CooperativeActor(**self.arch)).to(self.device)
        self.actor.eval();self.explore=explore;self.noise_std=noise_std;self.trace=[]
    def decide(self,obs):
        usage=obs['usage'].copy();actions=[]
        for r in sorted(obs['pending'],key=lambda x:(x['arrival'],x['id'])):
            mask=np.r_[np.all(usage+np.asarray(r['resources'])<=obs['capacity']+1e-9,axis=1),obs['cloud_enabled']]
            if not mask.any():actions.append((r['id'],None));continue
            x=features(obs,r,usage)
            with torch.no_grad():
                vector,choice=self.actor(torch.as_tensor(x,device=self.device)[None],torch.as_tensor(mask,device=self.device)[None],self.noise_std if self.explore else 0.)
            a=int(choice.item());target='cloud' if a==len(usage) else a
            if self.explore:self.trace.append((x,mask,vector[0].cpu().numpy(),float(obs['time']),a))
            if target!='cloud':usage[target]+=r['resources']
            actions.append((r['id'],target))
        return actions

def save_policy(policy,path,dataset,metadata):
    torch.save(dict(format=FORMAT,feature_version=FEATURES,environment_signature=policy.cfg.signature(),
                    environment=policy.cfg.dict(),algorithm='gat_madrl',implementation='C-MADDPG-inspired-cloud-adaptation',
                    dataset=dataset,arch=policy.arch,actor=policy.actor.state_dict(),metadata=metadata),path)

def load_policy(cfg,checkpoint,device='cpu',dataset=None):
    if checkpoint is None:raise ValueError('GAT-MADDPG v2 requires an explicit trained checkpoint; no random fallback')
    p=torch.load(checkpoint,map_location=device,weights_only=True)
    if p.get('format')!=FORMAT or p.get('feature_version')!=FEATURES:
        raise ValueError('Legacy GAT/PPO or paper-UAV checkpoint rejected; train the cloud v2 model')
    if p.get('environment_signature')!=cfg.signature():raise ValueError('Checkpoint/environment mismatch')
    if p.get('algorithm')!='gat_madrl' or (dataset is not None and p.get('dataset')!=dataset):raise ValueError('Checkpoint algorithm/dataset mismatch')
    policy=CloudPolicy(cfg,arch=p['arch'],device=device)
    policy.actor.load_state_dict(p['actor'],strict=True);policy.checkpoint_dataset=p['dataset']
    return policy

class Replay:
    def __init__(self,capacity=10000):self.capacity=capacity;self.rows=[];self.pos=0
    def add(self,row):
        if len(self.rows)<self.capacity:self.rows.append(row)
        else:self.rows[self.pos]=row
        self.pos=(self.pos+1)%self.capacity
    def sample(self,batch,device):
        idx=np.random.choice(len(self.rows),batch,replace=False)
        return [torch.as_tensor(np.stack([self.rows[i][k] for i in idx]),device=device) for k in range(7)]

def episode_transitions(trace,result,time_scale):
    """Dense completion-accounting reward; sum equals -(response+makespan)/scale.
    Training-only post-rollout accounting, never features supplied to policy.
    Same-time sequential reservations have zero elapsed reward.
    """
    metrics=result['metrics']
    if metrics['unfinished'] or metrics['infeasible']:raise ValueError('Incomplete rollout')
    if not trace:raise ValueError('No feasible decisions')
    tasks=sorted(result['tasks'],key=lambda r:r['finish'])
    finishes=np.array([r['finish'] for r in tasks])
    response=np.r_[0.,np.cumsum([(r['finish']-r['arrival'])/len(tasks) for r in tasks])]
    def cost_at(t):return t+response[np.searchsorted(finishes,t,side='right')]
    rows=[];total=0.
    for k,(x,m,a,t,_) in enumerate(trace):
        terminal=k==len(trace)-1
        end=metrics['makespan'] if terminal else trace[k+1][3]
        start=0. if k==0 else t
        reward=-(cost_at(end)-cost_at(start))/time_scale;total+=reward
        nx,nm=(np.zeros_like(x),np.ones_like(m)) if terminal else trace[k+1][:2]
        rows.append((x,m,a,np.float32(reward),nx,nm,np.float32(terminal)))
    target=-(metrics['avg_response']+metrics['makespan'])/time_scale
    if not np.isclose(total,target,rtol=1e-6,atol=1e-6):raise AssertionError('Reward accounting mismatch')
    return rows

class Learner:
    def __init__(self,cfg,arch=None,device='cpu',capacity=10000):
        self.cfg=cfg;self.arch=arch or dict(hidden=64,message_dim=16,feature_dim=32);self.device=device
        self.actor=CooperativeActor(**self.arch).to(device)
        self.critic=CentralQ(len(cfg.capacities),**self.arch).to(device)
        self.target_actor=copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic=copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=1e-4)
        self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=1e-3)
        self.replay=Replay(capacity);self.updates=0
    def update(self,batch=64):
        if len(self.replay.rows)<batch:return None
        x,m,a,r,nx,nm,done=self.replay.sample(batch,self.device)
        with torch.no_grad():
            na,_=self.target_actor(nx,nm)
            # gamma=1 for the finite episodic, undiscounted common cost.
            y=r+(1-done)*self.target_critic(nx,nm,na)
        qloss=(self.critic(x,m,a)-y).square().mean()
        self.critic_opt.zero_grad();qloss.backward();self._check(self.critic,qloss);self.critic_opt.step()
        self.critic.requires_grad_(False)
        try:
            self.actor_opt.zero_grad();pa,_=self.actor(x,m)
            aloss=-self.critic(x,m,pa).mean();aloss.backward();self._check(self.actor,aloss);self.actor_opt.step()
        finally:self.critic.requires_grad_(True)
        with torch.no_grad():
            for src,dst in [(self.actor,self.target_actor),(self.critic,self.target_critic)]:
                for p,tp in zip(src.parameters(),dst.parameters()):tp.lerp_(p,.005)
        self.updates+=1
        return dict(actor_loss=float(aloss.detach()),critic_loss=float(qloss.detach()))
    @staticmethod
    def _check(model,loss):
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite training gradient')
    def state_dict(self):
        return dict(nets={k:getattr(self,k).state_dict() for k in ['actor','critic','target_actor','target_critic','actor_opt','critic_opt']},replay=self.replay.__dict__,updates=self.updates)
    def load_state_dict(self,p):
        for k,s in p['nets'].items():getattr(self,k).load_state_dict(s)
        self.replay.__dict__.update(p['replay']);self.updates=p['updates']
