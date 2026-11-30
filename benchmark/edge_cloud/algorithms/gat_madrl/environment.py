"""Paper UAV/ID environment, deliberately separate from simenv.Environment."""
import numpy as np
import torch
from .physics import rates, energy_and_delay

class UAVEnvironment:
    def __init__(self,c,seed=None):
        self.c=c.validate();self.rng=np.random.default_rng(c.seed if seed is None else seed)

    def reset(self,n=None):
        c=self.c;n=int(self.rng.integers(c.n_min,c.n_max+1)) if n is None else n
        if not 1<=n<=c.n_max: raise ValueError('n must be in [1,n_max]')
        self.mask=np.zeros(c.n_max,dtype=bool)
        self.mask[self.rng.choice(c.n_max,n,replace=False)]=True
        self.ids=self.rng.uniform(0,c.area,(c.n_max,3));self.ids[:,2]=0
        self.uav=self.rng.uniform(0,[c.area,c.area,c.altitude])
        self.bits=self.rng.uniform(c.bits_min,c.bits_max,c.n_max)*self.mask
        self.speed=np.full(c.n_max,c.mean_id_speed)
        self.angle=self.rng.uniform(-np.pi,np.pi,c.n_max);self.mean_angle=self.angle.copy()
        self.offload=np.zeros(c.n_max);self.t=0
        self.last_up=rates(torch.tensor(self.uav),torch.tensor(self.ids),torch.tensor(self.mask),c)[0].numpy()
        return self.observation()

    def observation(self):
        c=self.c
        ids=np.column_stack((self.ids/c.area,(1-self.offload)*self.bits/c.bits_max,
                             self.offload*self.bits/c.bits_max,self.bits/c.bits_max,self.last_up/c.rate_scale))
        ids*=self.mask[:,None]
        return self.uav.astype(np.float32)/c.area,ids.astype(np.float32),self.mask.copy()

    def step(self,action):
        if self.t>=self.c.slots: raise RuntimeError('Episode finished; call reset')
        c=self.c;p={k:v.detach().cpu().double() for k,v in action['physical'].items()}
        mask=torch.tensor(self.mask).unsqueeze(0)
        energies,delays=energy_and_delay(p,mask,c)
        energy=float(energies.sum())
        if not np.isfinite(energy): raise FloatingPointError('Nonfinite energy')
        if float(delays.max())>c.dt+1e-5: raise ValueError('Latency constraint violated')
        if float(p['cpu'].sum())>c.max_cpu*(1+1e-6): raise ValueError('CPU constraint violated')
        self.uav=p['position'][0].numpy();self.offload=p['offload'][0].numpy()
        self.last_up=p['up'][0].numpy()
        k=c.mobility_memory
        self.speed=np.maximum(0,k*self.speed+(1-k)*c.mean_id_speed+np.sqrt(1-k*k)*self.rng.normal(0,c.speed_std,c.n_max))
        self.angle=k*self.angle+(1-k)*self.mean_angle+np.sqrt(1-k*k)*self.rng.normal(0,c.angle_std,c.n_max)
        self.ids[:,0]+=c.dt*self.speed*np.cos(self.angle)
        self.ids[:,1]+=c.dt*self.speed*np.sin(self.angle)
        self.ids[:,:2]=np.clip(self.ids[:,:2],0,c.area)
        self.t+=1
        return self.observation(),-energy/c.reward_scale,self.t>=c.slots,dict(energy_j=energy,max_latency=float(delays.max()),active_ids=int(self.mask.sum()))


def tensors(obs,device='cpu'):
    return tuple(torch.as_tensor(x,device=device).unsqueeze(0) for x in obs)
