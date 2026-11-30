from __future__ import annotations
from base import *
import time
from simenv.networks import ValueNet
class Forced(torch.nn.Module):
    def __init__(self,seq):super().__init__();self.seq=seq;self.i=0
    def forward(self,log_p):
        v=self.seq[self.i];self.i+=1
        return torch.full((log_p.shape[0],),v,dtype=torch.long,device=log_p.device)
class ForcedBatch(torch.nn.Module):
    def __init__(self,seq,device):
        super().__init__();self.seq=torch.tensor(seq,dtype=torch.long,device=device);self.i=0
    def forward(self,log_p):
        v=self.seq[:,self.i];self.i+=1;return v

def initialize(algorithm,cfg,device):
    if algorithm=='psnet':
        nc=original.config(task_n=0,batch=1,decode='sampling',delay=cfg.network_delay)
        model=original.PSNet(nc,None,torch.device(device));model._cfg=nc
        nets=[model.act_net_1,model.act_net_2,model.cri_net_1,model.cri_net_2]
        opts=[model.act_optim_1,model.act_optim_2,model.cri_optim_1,model.cri_optim_2]
        sched=[model.act_lr_scheduler_1,model.act_lr_scheduler_2,model.cri_lr_scheduler_1,model.cri_lr_scheduler_2]
        for n in nets:n.eval()
        return model,nets,opts,sched
    model=GATPolicy(cfg,hidden=32,device=device,training=True)
    critic=ValueNet(16*(len(cfg.capacities)+2),hidden_dim=32).to(device)
    nets=[model.actor,critic];opts=[torch.optim.Adam(list(model.actor.parameters())+list(critic.parameters()),lr=1e-4)]
    return model,nets,opts,[]
def update_ps(model,nets,opts,sched,cfg,tasks,dataset,seed,device):
    started=time.perf_counter()
    policy=OnlinePSNET(cfg,ps_state(model,cfg,dataset,{}),seed)
    result=Environment(tasks,cfg).run(policy);valid_result(result);trace=policy.trace
    print('  rollout seconds=%.1f decisions=%d; updating'%(time.perf_counter()-started,len(trace)),flush=True)
    if not trace:raise RuntimeError('No PSNET decisions')
    target=[result['metrics']['avg_response']/cfg.time_scale,result['metrics']['makespan']/cfg.time_scale]
    for o in opts:o.zero_grad(set_to_none=False)
    # Explicit zeros preserve Adam momentum updates on all-singleton episodes.
    for n in nets[:2]:
        for p in n.parameters():p.grad=torch.zeros_like(p)
    totals=[0.,0.,0.,0.]
    groups={}
    for row in trace:groups.setdefault(len(row['input_features']),[]).append(row)
    for n,rows in groups.items():
        for start in range(0,len(rows),64):
            batch=rows[start:start+64]
            x=torch.tensor(np.asarray([r['input_features'] for r in batch]),dtype=torch.float32,device=device)
            for j in range(2):
                actor=nets[j];critic=nets[j+2]
                v=critic(x).reshape(-1);t=torch.full_like(v,target[j])
                closs=((v-t)**2).sum()/len(trace)
                if n>1:
                    old=actor.task_selecter
                    actor.task_selecter=ForcedBatch([r['actor%d_permutation'%(j+1)] for r in batch],device)
                    try:pi,ll=actor(x,torch.device(device))
                    finally:actor.task_selecter=old
                    aloss=((t-v.detach())*ll).sum()
                    if not torch.isfinite(aloss):raise RuntimeError('Nonfinite actor loss')
                    aloss.backward();totals[j]+=float(aloss.detach())
                if not torch.isfinite(closs):raise RuntimeError('Nonfinite critic loss')
                closs.backward();totals[j+2]+=float(closs.detach())
    gradients=[]
    for n in nets:
        g=torch.nn.utils.clip_grad_norm_(n.parameters(),1.)
        if not torch.isfinite(g):raise RuntimeError('Nonfinite gradient')
        gradients.append(float(g))
    for o in opts:o.step()
    for s in sched:s.step()
    return result,dict(losses=totals,decisions=len(trace),multi_task_decisions=sum(len(r['pending_ids'])>1 for r in trace))

def update_gat(model,nets,opts,cfg,tasks,device):
    model.trace=[];result=Environment(tasks,cfg).run(model);cost=valid_result(result)
    if not model.trace:raise RuntimeError('No GAT actions')
    feats,masks,acts,logs=zip(*model.trace)
    x=torch.as_tensor(np.stack(feats),device=device);mask=torch.as_tensor(np.stack(masks),device=device)
    act=torch.tensor(acts,device=device);old=torch.tensor(logs,device=device);critic=nets[1]
    returns=torch.full((len(acts),),-cost/cfg.time_scale,device=device)
    with torch.no_grad():adv=returns-critic(x.flatten(1))
    losses=[]
    # Chunked accumulation gives the same full-batch mean, with bounded GAT activations.
    for _ in range(2):
        opts[0].zero_grad();total=0.
        for start in range(0,len(acts),256):
            sl=slice(start,start+256);logits=model.actor(x[sl]).masked_fill(~mask[sl],-1e9)
            dist=torch.distributions.Categorical(logits=logits);ratio=(dist.log_prob(act[sl])-old[sl]).exp()
            loss=(-torch.minimum(ratio*adv[sl],ratio.clamp(.8,1.2)*adv[sl]).sum()+.5*((critic(x[sl].flatten(1))-returns[sl])**2).sum()-.01*dist.entropy().sum())/len(acts)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite GAT loss')
            loss.backward();total+=float(loss.detach())
        g=torch.nn.utils.clip_grad_norm_(list(model.actor.parameters())+list(critic.parameters()),1.)
        if not torch.isfinite(g):raise RuntimeError('Nonfinite GAT gradient')
        opts[0].step();losses.append(total)
    return result,dict(losses=losses,actions=len(acts),gradient_norm=float(g))
