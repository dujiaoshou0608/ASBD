"""Xu et al. (2025), workload-aware discrete SAC: finite-job adaptation.
See REPRODUCTION.md for explicit differences from the paper's M/M/1 model.
"""
from pathlib import Path
from collections import deque
import copy, random
import numpy as np
import torch
from torch import nn

FORMAT = 'sac-workload-common-v1'

def reward_components(previous_delay, delay, previous_variability, variability, theta):
    if not 0 <= theta <= 1:
        raise ValueError('theta must be in [0,1]')
    rt = float(previous_delay > delay)
    qv = float(previous_variability > variability)
    return (1-theta)*rt + theta*qv, rt, qv


def mlp(dim, hidden, out):
    layers = []
    for n in hidden:
        layers += [nn.Linear(dim, n), nn.ReLU()]
        dim = n
    return nn.Sequential(*layers, nn.Linear(dim, out))


def distribution(actor, state, mask):
    if not torch.all(mask.bool().any(-1)):
        raise ValueError('Empty feasible action set')
    logits = actor(state).masked_fill(~mask.bool(), -1e9)
    logp = torch.log_softmax(logits, dim=-1)
    probs = logp.exp() * mask
    # Invalid actions contribute exactly zero to both objectives.
    return probs, logp.masked_fill(~mask.bool(), 0.)


class Learner:
    def __init__(self, cfg, device='cpu', capacity=5000):
        self.device = device
        self.dim, self.actions = 10 + 5*len(cfg.capacities), len(cfg.capacities)+1
        self.actor = mlp(self.dim, [128, 64], self.actions).to(device)
        self.q1 = mlp(self.dim, [256], self.actions).to(device)
        self.q2 = mlp(self.dim, [256], self.actions).to(device)
        self.t1, self.t2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for net in (self.t1, self.t2):
            net.requires_grad_(False)
        self.opts = [torch.optim.Adam(n.parameters(), lr=1e-4) for n in (self.actor,self.q1,self.q2)]
        self.log_alpha = torch.tensor(np.log(.2), dtype=torch.float32, device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=1e-4)
        self.gamma, self.tau = .99, .01
        self.replay = deque(maxlen=capacity)
        self.updates = 0

    def update(self, batch_size=256):
        if len(self.replay) < batch_size:
            return None
        rows = random.sample(list(self.replay), batch_size)
        s, mask, a, r, ns, nm, done = [torch.as_tensor(np.asarray(v), dtype=torch.float32, device=self.device) for v in zip(*rows)]
        with torch.no_grad():
            p, lp = distribution(self.actor, ns, nm)
            v = (p*(torch.minimum(self.t1(ns),self.t2(ns))-self.log_alpha.exp()*lp)).sum(-1)
            target = r + self.gamma*(1-done)*v
        qloss = []
        for q, opt in zip((self.q1,self.q2), self.opts[1:]):
            loss = (q(s).gather(1,a.long()[:,None]).squeeze(1)-target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite critic loss')
            opt.zero_grad(); loss.backward(); opt.step()
            qloss.append(float(loss.detach()))
        p, lp = distribution(self.actor,s,mask)
        with torch.no_grad():
            q = torch.minimum(self.q1(s),self.q2(s))
        aloss = (p*(self.log_alpha.exp().detach()*lp-q)).sum(-1).mean()
        self.opts[0].zero_grad(); aloss.backward()
        gradient = sum(float(x.grad.abs().sum()) for x in self.actor.parameters() if x.grad is not None)
        if not np.isfinite(gradient) or not torch.isfinite(aloss):
            raise FloatingPointError('Nonfinite actor gradient/loss')
        self.opts[0].step()
        entropy = -(p*lp).sum(-1)
        target_entropy = .98*mask.sum(-1).log()
        alpha_loss = (self.log_alpha.exp()*(entropy-target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()
        with torch.no_grad():
            for source,target_net in ((self.q1,self.t1),(self.q2,self.t2)):
                for a1,b1 in zip(source.parameters(),target_net.parameters()):
                    b1.mul_(1-self.tau).add_(a1,alpha=self.tau)
        self.updates += 1
        return dict(critic_losses=qloss,actor_loss=float(aloss.detach()),actor_gradient_l1=gradient,
                    alpha=float(self.log_alpha.exp().detach()))

    def state_dict(self):
        return dict(nets=[n.state_dict() for n in (self.actor,self.q1,self.q2,self.t1,self.t2)],
                    opts=[o.state_dict() for o in self.opts],log_alpha=self.log_alpha.detach().cpu(),
                    alpha_opt=self.alpha_opt.state_dict(),replay=list(self.replay),updates=self.updates)

    def load_state_dict(self, state):
        for n,v in zip((self.actor,self.q1,self.q2,self.t1,self.t2),state['nets']): n.load_state_dict(v)
        for o,v in zip(self.opts,state['opts']): o.load_state_dict(v)
        with torch.no_grad(): self.log_alpha.copy_(state['log_alpha'].to(self.device))
        self.alpha_opt.load_state_dict(state['alpha_opt'])
        self.replay.clear(); self.replay.extend(state['replay']); self.updates=state['updates']


def features(obs, task, usage, cloud_count):
    cap = np.asarray(obs['capacity']); scale=obs['time_scale']
    return np.asarray(list(np.asarray(task['resources'])/cap.max(axis=0)) +
        [task['duration']/scale,(obs['time']-task['arrival'])/scale] +
        (usage/cap).flatten().tolist() + list(obs['speeds']) +
        [cloud_count/obs['cloud_slots'], (obs['cloud_queue'] or 0)/obs['cloud_slots'],
         obs['network_delay']/scale], dtype=np.float32)


def load_vector(usage, cap, cloud_count, slots, enabled):
    # Finite-job counterpart of paper queue utilization Lambda/mu.
    edge = np.max(np.maximum(usage,0)/cap,axis=1)
    return np.r_[edge,cloud_count/slots] if enabled else edge


class Policy:
    def __init__(self, cfg, actor, seed=2026, device='cpu', explore=False, dataset=None):
        self.cfg,self.actor,self.device,self.explore=cfg,actor,device,explore
        self.rng=np.random.default_rng(seed);self.trace=[];self.checkpoint_dataset=dataset
        self._cloud_sent={}  # Own dispatches in transit, not hidden environment records.
    def decide(self, obs):
        usage=obs['usage'].copy();cap=obs['capacity'];actions=[]
        for key,ready in list(self._cloud_sent.items()):
            if ready<=obs['time']+1e-9: del self._cloud_sent[key]
        cloud_count=(obs['cloud_busy'] or 0)+(obs['cloud_queue'] or 0)+len(self._cloud_sent)
        pending=sorted(obs['pending'],key=lambda r:(r['arrival'],r['id']))
        pending_demand=sum((np.asarray(t['resources']) for t in pending),start=np.zeros(4))
        for task in pending:
            mask=np.r_[np.all(usage+task['resources']<=cap+1e-9,axis=1),obs['cloud_enabled']].astype(np.float32)
            if not mask.any(): continue
            # Observed offered load, with visible waiting demand; bounded mixing weight.
            load=load_vector(usage,cap,cloud_count,obs['cloud_slots'],obs['cloud_enabled'])
            pending_load=float(np.max(pending_demand/cap.sum(axis=0)))*len(cap)
            theta=float(np.clip((load.sum()+pending_load)/len(load),0,1))
            state=np.r_[features(obs,task,usage,cloud_count),theta].astype(np.float32)
            with torch.no_grad():
                p,_=distribution(self.actor,torch.as_tensor(state[None],device=self.device),torch.as_tensor(mask[None],device=self.device))
                p=p[0].cpu().numpy().astype(float);p/=p.sum()
            action=int(self.rng.choice(len(p),p=p)) if self.explore else int(p.argmax())
            target='cloud' if action==len(cap) else action
            if target=='cloud':
                cloud_count+=1
                self._cloud_sent[task['id']]=obs['time']+obs['network_delay']
            else: usage[action]+=task['resources']
            pending_demand-=task['resources']
            q=load_vector(usage,cap,cloud_count,obs['cloud_slots'],obs['cloud_enabled'])
            self.trace.append(dict(id=task['id'],state=state,mask=mask,action=action,theta=theta,
                                   queue_variability=float(np.std(q,ddof=0))))
            actions.append((task['id'],target))
        return actions


def transitions(policy, result, window=5):
    """Delayed observed rewards. Never exposes final response to online policy."""
    records={t['id']:t for t in result['tasks']}; trace=policy.trace
    out=[]; reward_trace=[]; total=0.; previous_d=0.;previous_v=0.
    dwindow=deque(maxlen=window);vwindow=deque(maxlen=window)
    for i,row in enumerate(trace):
        task=records[row['id']]
        if task['status']!='completed': raise ValueError('Incomplete rollout')
        total+=task['finish']-task['arrival']; delay=total/(i+1)
        var=row['queue_variability']
        reward,rt,qv=reward_components(previous_d,delay,previous_v,var,row['theta'])
        nxt=trace[i+1] if i+1<len(trace) else row
        out.append((row['state'],row['mask'],row['action'],reward,nxt['state'],nxt['mask'],float(i+1==len(trace))))
        dwindow.append(delay);vwindow.append(var)
        reward_trace.append(dict(task_id=row['id'],delay=delay,variability=var,theta=row['theta'],
            reward=reward,response_improved=rt,queue_improved=qv,
            window_delay=float(np.mean(dwindow)),window_variability=float(np.mean(vwindow))))
        previous_d,previous_v=delay,var
    return out,reward_trace


def save_policy(learner,cfg,dataset,path,metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    state=dict(format=FORMAT,algorithm='sac',dataset=dataset,environment_signature=cfg.signature(),
               actor=learner.actor.state_dict(),metadata=metadata)
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)


def make_policy(config,checkpoint=None,dataset=None,seed=2026,device='cpu',**kwargs):
    if dataset is None: raise ValueError('Explicit dataset required')
    path=Path(checkpoint) if checkpoint else Path(__file__).parent/'model'/dataset/'sac.pt'
    state=torch.load(path,map_location=device,weights_only=True)
    if state['format']!=FORMAT or state['environment_signature']!=config.signature():
        raise ValueError('SAC format/environment mismatch')
    if state['dataset']!=dataset: raise ValueError('SAC dataset mismatch')
    actor=mlp(10+5*len(config.capacities),[128,64],len(config.capacities)+1).to(device)
    actor.load_state_dict(state['actor'],strict=True);actor.eval()
    return Policy(config,actor,seed,device,dataset=dataset)
