"""Existing PSNET dual-pointer and cloud-v2 GAT learners; no new architecture."""
from __future__ import annotations
import copy
import numpy as np
import torch
from algorithms.psnet import reproduction as original
from algorithms.psnet.online_adapter import PSNETAlignedPolicy,parameter_hash
from algorithms.gat_madrl.cloud_agent import CloudPolicy, Learner, episode_transitions, save_policy, load_policy

PS_FORMAT = 'psnet-common-online-v2'

class PSPolicy(PSNETAlignedPolicy):
    def __init__(self, cfg, state, seed):
        if state.get('format') != PS_FORMAT or state.get('environment_signature') != cfg.signature():
            raise ValueError('PSNET format/environment mismatch')
        super().__init__(cfg, verification_only=True, seed=seed, decode='sampling')
        for actor, key in zip(self.actors, ('actor', 'actor2')):
            actor.load_state_dict(state[key], strict=True)
        self.initial_parameter_hash = parameter_hash(self.actors)
        self.checkpoint_dataset = state['dataset']
        self.contract.update(weights='common-online-pressure-trained', training_performed=True)

class ForcedBatch(torch.nn.Module):
    def __init__(self, seq, device):
        super().__init__(); self.seq = torch.tensor(seq, device=device, dtype=torch.long); self.i = 0
    def forward(self, log_p):
        v = self.seq[:, self.i]; self.i += 1; return v

class PSBackend:
    filename = 'psnet.ckpt'
    def __init__(self, cfg, dataset, args):
        self.cfg, self.dataset, self.device = cfg, dataset, args.device
        self.nc = original.config(task_n=0, batch=1, decode='sampling', delay=cfg.network_delay)
        self.model = original.PSNet(self.nc, None, torch.device(self.device))
        m = self.model
        self.nets = [m.act_net_1, m.act_net_2, m.cri_net_1, m.cri_net_2]
        self.opts = [m.act_optim_1, m.act_optim_2, m.cri_optim_1, m.cri_optim_2]
        self.sched = [m.act_lr_scheduler_1, m.act_lr_scheduler_2, m.cri_lr_scheduler_1, m.cri_lr_scheduler_2]
        for n in self.nets: n.eval()
        self.updates = 0
    def payload(self, metadata=None):
        return dict(format=PS_FORMAT, algorithm='psnet', dataset=self.dataset,
                    environment_signature=self.cfg.signature(), config=vars(self.nc), metadata=metadata or {},
                    **{k: n.state_dict() for k, n in zip(('actor','actor2','critic','critic2'), self.nets)})
    def policy(self, seed, explore=False, episode=1):
        return PSPolicy(self.cfg, self.payload(), seed)
    def update(self, policy, result, args):
        trace = policy.trace
        if not trace: raise RuntimeError('No PSNET decisions')
        targets = [result['metrics']['avg_response']/self.cfg.time_scale,
                   result['metrics']['makespan']/self.cfg.time_scale]
        for opt in self.opts: opt.zero_grad(set_to_none=True)
        before = [[p.detach().clone() for p in n.parameters()] for n in self.nets[:2]]
        totals = [0.,0.,0.,0.]; groups = {}
        for row in trace: groups.setdefault(len(row['input_features']), []).append(row)
        for n, rows in groups.items():
            # Bound activation memory for long pointer sequences; never truncate pending tasks.
            chunk = max(1, min(64, 4096//max(1,n*n)))
            for start in range(0,len(rows),chunk):
                batch = rows[start:start+chunk]
                x = torch.tensor(np.asarray([r['input_features'] for r in batch]), dtype=torch.float32, device=self.device)
                for j in range(2):
                    actor, critic = self.nets[j], self.nets[j+2]
                    v = critic(x).reshape(-1); t = torch.full_like(v, targets[j])
                    closs = ((v-t)**2).sum()/len(trace)
                    if n > 1:
                        old = actor.task_selecter
                        actor.task_selecter = ForcedBatch([r['actor%d_permutation'%(j+1)] for r in batch],self.device)
                        try: _, ll = actor(x, torch.device(self.device))
                        finally: actor.task_selecter = old
                        # One mean over decisions, independent of grouping/chunk size.
                        aloss = ((t-v.detach())*ll).sum()/len(trace)
                        if not torch.isfinite(aloss): raise FloatingPointError('Nonfinite actor loss')
                        aloss.backward(); totals[j] += float(aloss.detach())
                    if not torch.isfinite(closs): raise FloatingPointError('Nonfinite critic loss')
                    closs.backward(); totals[j+2] += float(closs.detach())
        norms = []
        for net in self.nets:
            g = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(g): raise FloatingPointError('Nonfinite gradient')
            norms.append(float(g))
        for j, (opt, sched) in enumerate(zip(self.opts,self.sched)):
            # A singleton-only episode has no actor learning signal; no Adam momentum-only update.
            if j >= 2 or norms[j] > 0: opt.step(); sched.step()
        self.updates += 1
        delta = [sum(float((p.detach()-b).square().sum()) for p,b in zip(net.parameters(),old))**.5
                 for net,old in zip(self.nets[:2],before)]
        return dict(losses=totals,gradient_norms=norms,actor_delta_l2=delta,
                    multi_task_decisions=sum(len(r['pending_ids'])>1 for r in trace),
                    decisions=len(trace),updates=self.updates,
                    actor_learning_signal=any(v>0 for v in norms[:2]))
    def save(self,path,metadata): torch.save(self.payload(metadata),path)
    def load_policy(self,path,seed):
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['dataset'] != self.dataset: raise ValueError('Dataset mismatch')
        return PSPolicy(self.cfg,state,seed)
    def state_dict(self):
        return dict(nets=[n.state_dict() for n in self.nets],opts=[o.state_dict() for o in self.opts],
                    sched=[s.state_dict() for s in self.sched],updates=self.updates)
    def load_state_dict(self,state):
        for objs,key in ((self.nets,'nets'),(self.opts,'opts'),(self.sched,'sched')):
            for obj,s in zip(objs,state[key]): obj.load_state_dict(s)
        self.updates = state['updates']

class GATBackend:
    filename = 'gat_madrl.pt'
    def __init__(self,cfg,dataset,args):
        self.cfg,self.dataset,self.device=cfg,dataset,args.device
        self.learner=Learner(cfg,device=args.device,capacity=args.replay_capacity)
    def policy(self,seed,explore=False,episode=1):
        l=self.learner
        return CloudPolicy(self.cfg,l.actor,l.arch,self.device,explore=explore,noise_std=max(.02,.2*.995**(episode-1)))
    def update(self,policy,result,args):
        rows=episode_transitions(policy.trace,result,self.cfg.time_scale)
        for row in rows:self.learner.replay.add(row)
        before=[p.detach().clone() for p in self.learner.actor.parameters()]
        losses=[];gradient_l1=0.
        for _ in range(args.updates_per_episode):
            loss=self.learner.update(args.batch_size)
            if loss is not None:
                losses.append(loss)
                gradient_l1+=sum(float(p.grad.abs().sum()) for p in self.learner.actor.parameters() if p.grad is not None)
        delta=sum(float((p.detach()-b).square().sum()) for p,b in zip(self.learner.actor.parameters(),before))**.5
        return dict(transitions=len(rows),updates=self.learner.updates,
                    losses=losses,actor_gradient_l1=gradient_l1,actor_delta_l2=delta,
                    actor_learning_signal=bool(gradient_l1>0 and delta>0))
    def save(self,path,metadata): save_policy(self.policy(0),path,self.dataset,metadata)
    def load_policy(self,path,seed): return load_policy(self.cfg,path,device=self.device,dataset=self.dataset)
    def state_dict(self): return self.learner.state_dict()
    def load_state_dict(self,state): self.learner.load_state_dict(state)

def make_backend(algorithm,cfg,dataset,args):
    return (PSBackend if algorithm=='psnet' else GATBackend)(cfg,dataset,args)
