"""Equations (35)-(43): replay, joint deterministic gradients and soft targets."""
import copy
import numpy as np
import torch
from .networks import CooperativeActor,CentralCritic

class ReplayBuffer:
    def __init__(self,capacity): self.capacity=capacity;self.rows=[];self.cursor=0
    def add(self,obs,action,reward,next_obs,done):
        row=tuple(np.array(x,copy=True) for x in (*obs,action,np.float32(reward),*next_obs,np.float32(done)))
        if len(self.rows)<self.capacity:self.rows.append(row)
        else:self.rows[self.cursor]=row
        self.cursor=(self.cursor+1)%self.capacity
    def sample(self,size,device):
        idx=np.random.choice(len(self.rows),size,replace=False)
        return [torch.as_tensor(np.stack([self.rows[i][j] for i in idx]),device=device) for j in range(9)]
    def state_dict(self):return dict(rows=self.rows,cursor=self.cursor,capacity=self.capacity)
    def load_state_dict(self,state):self.rows=state['rows'];self.cursor=state['cursor'];self.capacity=state['capacity']
    def __len__(self):return len(self.rows)

class Learner:
    def __init__(self,c,device='cpu'):
        self.c=c;self.device=device
        self.actor=CooperativeActor(c).to(device);self.critic=CentralCritic(c).to(device)
        self.target_actor=copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic=copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=c.actor_lr)
        self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=c.critic_lr)
        self.replay=ReplayBuffer(c.replay_capacity)

    def update(self):
        c=self.c
        if len(self.replay)<c.batch_size:return None
        u,i,m,a,r,nu,ni,nm,done=self.replay.sample(c.batch_size,self.device)
        with torch.no_grad():
            na=self.target_actor(nu,ni,nm)['vector']
            target=r+c.gamma*(1-done)*self.target_critic(nu,ni,nm,na)
        loss_q=(self.critic(u,i,m,a)-target).square().mean()
        self.critic_opt.zero_grad();loss_q.backward()
        self.check_grad(self.critic,loss_q);self.critic_opt.step()
        self.critic.requires_grad_(False)
        try:
            loss_actor=-self.critic(u,i,m,self.actor(u,i,m)['vector']).mean()
            self.actor_opt.zero_grad();loss_actor.backward()
            self.check_grad(self.actor,loss_actor);self.actor_opt.step()
        finally:self.critic.requires_grad_(True)
        with torch.no_grad():
            for online,target_net,tau in [(self.actor,self.target_actor,c.tau_actor),(self.critic,self.target_critic,c.tau_critic)]:
                for p,tp in zip(online.parameters(),target_net.parameters()):tp.lerp_(p,tau)
        return dict(critic_loss=float(loss_q.detach()),actor_loss=float(loss_actor.detach()))

    @staticmethod
    def check_grad(net,loss):
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        for p in net.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite gradient')

    def state_dict(self):
        return {k:getattr(self,k).state_dict() for k in ('actor','critic','target_actor','target_critic','actor_opt','critic_opt','replay')}
    def load_state_dict(self,state):
        for k,v in state.items():getattr(self,k).load_state_dict(v)
