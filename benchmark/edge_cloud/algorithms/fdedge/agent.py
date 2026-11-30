"""FDEdge common-environment adaptation. No future-task information in policy."""
from pathlib import Path
import collections, random
import numpy as np
import torch
from .vendor.fdsac_model import FDSAC
FORMAT='fdedge-common-v1'

def build(cfg,device='cpu'):
    m=len(cfg.capacities); a=m+1
    model=FDSAC(9+5*m,128,a,1e-4,1e-3,.01,3e-4,.98*np.log(a),.005,.95,5,device)
    # Upstream alpha was a CPU leaf even when networks use CUDA.
    model.log_alpha=torch.tensor(np.log(.01),dtype=torch.float32,device=device,requires_grad=True)
    model.log_alpha_optimizer=torch.optim.Adam([model.log_alpha],lr=3e-4)
    return model

def features(obs,r,usage):
    cap=np.asarray(obs['capacity']);scale=obs['time_scale']
    return np.asarray(list(np.asarray(r['resources'])/cap.max(axis=0))+[
        r['duration']/scale,(obs['time']-r['arrival'])/scale]+
        (usage/cap).flatten().tolist()+list(obs['speeds'])+[
        (obs['cloud_busy'] or 0)/obs['cloud_slots'],(obs['cloud_queue'] or 0)/obs['cloud_slots'],obs['network_delay']/scale],dtype=np.float32)

def masked(actor,s,h,mask):
    p=actor(s,h)*mask
    return p/p.sum(-1,keepdim=True).clamp_min(1e-20)

class Policy:
    def __init__(self,cfg,model,seed=2026,memory=None,dataset=None):
        self.cfg=cfg;self.model=model;self.device=model.device
        self.memory={} if memory is None else memory
        self.rng=np.random.default_rng(seed);self.trace=[];self.checkpoint_dataset=dataset
    def decide(self,obs):
        usage=obs['usage'].copy();actions=[]
        for r in sorted(obs['pending'],key=lambda x:(x['arrival'],x['id'])):
            mask=np.r_[np.all(usage+np.asarray(r['resources'])<=obs['capacity']+1e-9,axis=1),obs['cloud_enabled']].astype(np.float32)
            if not mask.any():continue
            # Instance-local (arrival slot, task id), persistent only within this train instance.
            key=(int(r['arrival']/self.cfg.control_interval),r['id'])
            if key not in self.memory:self.memory[key]=self.rng.normal(size=len(mask)).astype(np.float32)
            h=self.memory[key].copy();s=features(obs,r,usage)
            with torch.no_grad():
                p=masked(self.model.actor,torch.as_tensor(s[None],device=self.device),torch.as_tensor(h[None],device=self.device),torch.as_tensor(mask[None],device=self.device))[0].cpu().numpy()
            # Select only feasible actions, including the all-zero probability case.
            if not np.isfinite(p).all():
                raise ValueError('FDEdge produced non-finite action probabilities')
            a=int(np.where(mask > 0, p, -np.inf).argmax())
            self.memory[key]=p.copy()
            self.trace.append(dict(id=r['id'],state=s,latent=h,mask=mask,action=a))
            target='cloud' if a==len(usage) else a
            actions.append((r['id'],target))
            if target!='cloud':usage[a]+=r['resources']
        return actions

def transitions(policy,result):
    rows=policy.trace;tasks={r['id']:r for r in result['tasks']};out=[]
    for i,r in enumerate(rows):
        t=tasks[r['id']]
        if t['status']!='completed':raise RuntimeError('Incomplete task; refuse training')
        nxt=rows[i+1] if i+1<len(rows) else r
        out.append((r['state'],r['latent'],r['mask'],r['action'],
                    -(t['finish']-t['arrival'])/policy.cfg.time_scale,
                    nxt['state'],nxt['latent'],nxt['mask'],float(i+1==len(rows))))
    return out

def update(model,replay,batch_size):
    if len(replay)<batch_size:return None
    batch=random.sample(list(replay),batch_size)
    s,h,mask,a,r,ns,nh,nmask,done=[torch.as_tensor(np.asarray(x),device=model.device,dtype=torch.float32) for x in zip(*batch)]
    with torch.no_grad():
        p=masked(model.actor,ns,nh,nmask);lp=p.clamp_min(1e-8).log()
        v=(p*(torch.minimum(model.target_1(ns),model.target_2(ns))-model.log_alpha.exp()*lp)).sum(-1)
        target=r+model.gamma*(1-done)*v
    losses=[]
    for critic,opt in [(model.critic_1,model.critic_1_optimizer),(model.critic_2,model.critic_2_optimizer)]:
        loss=(critic(s).gather(1,a.long()[:,None]).squeeze(1)-target).square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(critic.parameters(),10);opt.step();losses.append(float(loss.detach()))
    p=masked(model.actor,s,h,mask);lp=p.clamp_min(1e-8).log()
    with torch.no_grad():q=torch.minimum(model.critic_1(s),model.critic_2(s))
    loss=(p*(model.log_alpha.exp().detach()*lp-q)).sum(-1).mean()
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite actor loss')
    model.actor_optimizer.zero_grad();loss.backward()
    grad=float(torch.nn.utils.clip_grad_norm_(model.actor.parameters(),10))
    if not np.isfinite(grad):raise FloatingPointError('Nonfinite gradient')
    model.actor_optimizer.step()
    entropy=-(p*lp).sum(-1)
    desired=.98*mask.sum(-1).clamp_min(1).log()
    aloss=((entropy-desired).detach()*model.log_alpha.exp()).mean()
    model.log_alpha_optimizer.zero_grad();aloss.backward();model.log_alpha_optimizer.step()
    model.soft_update(model.critic_1,model.target_1);model.soft_update(model.critic_2,model.target_2)
    return dict(critic_losses=losses,actor_loss=float(loss.detach()),actor_gradient=grad)

def save(model,cfg,dataset,path,metadata):
    state=dict(format=FORMAT,dataset=dataset,environment_signature=cfg.signature(),metadata=metadata,
               actor=model.actor.state_dict(),critic1=model.critic_1.state_dict(),critic2=model.critic_2.state_dict())
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)

def make_policy(config,checkpoint=None,dataset=None,seed=2026,device='cpu',**kwargs):
    if checkpoint is None:
        if dataset is None:raise ValueError('FDEdge requires explicit dataset or checkpoint')
        checkpoint=Path(__file__).parent/'model'/dataset/'fdedge.pt'
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    if state['format']!=FORMAT or state['environment_signature']!=config.signature():raise ValueError('FDEdge format/environment mismatch')
    if dataset is not None and state['dataset']!=dataset:raise ValueError('FDEdge dataset mismatch')
    model=build(config,device);model.actor.load_state_dict(state['actor'],strict=True)
    return Policy(config,model,seed,dataset=state['dataset'])
