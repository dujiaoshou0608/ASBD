"""TD3 over continuous scoring controls, followed by a feasible discrete decoder.
Not a reproduction of the paper's CPU-frequency action space.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn

class Actor(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,4),nn.Tanh())
        nn.init.uniform_(self.net[-2].weight,-.003,.003);nn.init.zeros_(self.net[-2].bias)
    def forward(self,s):return self.net(s)

class Critic(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim+4,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,s,a):return self.net(torch.cat((s,a),-1))

class TD3:
    def __init__(self,dim,device='cpu',lr=3e-4,tau=.005,policy_delay=2,target_noise=.2,noise_clip=.5):
        self.dim=dim;self.device=torch.device(device);self.tau=tau;self.delay=policy_delay
        self.noise=target_noise;self.clip=noise_clip;self.updates=0
        self.actor=Actor(dim).to(device);self.q1=Critic(dim).to(device);self.q2=Critic(dim).to(device)
        self.at=copy.deepcopy(self.actor);self.q1t=copy.deepcopy(self.q1);self.q2t=copy.deepcopy(self.q2)
        for net in (self.at,self.q1t,self.q2t):net.requires_grad_(False)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=lr)
        self.qo=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=lr)
    def choose(self,s,noise=0.,rng=None,random_action=False):
        if random_action:return rng.uniform(-1,1,4).astype(np.float32)
        with torch.no_grad():a=self.actor(torch.as_tensor(s,dtype=torch.float32,device=self.device)).cpu().numpy()
        if noise:a=a+rng.normal(0,noise,a.shape)
        return np.clip(a,-1,1).astype(np.float32)
    def update(self,batch):
        s,a,r,ns,discount=zip(*batch)
        tensor=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=self.device)
        s,a,ns=tensor(s),tensor(a),tensor(ns);r=tensor(r).reshape(-1,1);d=tensor(discount).reshape(-1,1)
        with torch.no_grad():
            na=(self.at(ns)+(torch.randn_like(a)*self.noise).clamp(-self.clip,self.clip)).clamp(-1,1)
            target=r+d*torch.minimum(self.q1t(ns,na),self.q2t(ns,na))
        loss=((self.q1(s,a)-target)**2).mean()+((self.q2(s,a)-target)**2).mean()
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite critic loss')
        self.qo.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(list(self.q1.parameters())+list(self.q2.parameters()),10.);self.qo.step()
        self.updates+=1;aloss=None;grad=None
        if self.updates%self.delay==0:
            self.q1.requires_grad_(False)
            aloss=-self.q1(s,self.actor(s)).mean()
            self.ao.zero_grad();aloss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(),10.));self.ao.step();self.q1.requires_grad_(True)
            with torch.no_grad():
                for net,target_net in ((self.actor,self.at),(self.q1,self.q1t),(self.q2,self.q2t)):
                    for p,t in zip(net.parameters(),target_net.parameters()):t.lerp_(p,self.tau)
        return dict(critic_loss=float(loss.detach()),actor_loss=None if aloss is None else float(aloss.detach()),actor_grad_norm=grad,updates=self.updates)
    def state(self):
        return {k:getattr(self,k).state_dict() for k in ('actor','q1','q2','at','q1t','q2t','ao','qo')}|{'updates':self.updates}
    def restore(self,state):
        for k in ('actor','q1','q2','at','q1t','q2t','ao','qo'):getattr(self,k).load_state_dict(state[k])
        self.updates=state['updates']
