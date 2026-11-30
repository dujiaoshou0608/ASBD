"""Short-chain and formal-training entrypoint. Validation chooses checkpoints.
GAT: clipped PPO on terminal episode reward. PSNET: original dual actor/critic
cost-gradient estimator with a shared execution engine and online pending batches.
"""
import argparse,json,copy,random
from pathlib import Path
import numpy as np
import torch
from .core import Environment
from .config import Config
from .instances import select_instances
from .learned import GATPolicy,PSNETPolicy,save_policy,load_policy
from .networks import ValueNet

def cost(result):
    m=result['metrics'];return (m['avg_response'] or 0)+m['makespan']+10000*(m['unfinished']+m['infeasible'])

def main(default_algorithm=None):
    p=argparse.ArgumentParser()
    p.add_argument('--algorithm',choices=['psnet','gat_madrl'],default=default_algorithm,required=default_algorithm is None)
    p.add_argument('--manifest',required=True);p.add_argument('--dataset',required=True);p.add_argument('--config')
    p.add_argument('--server-m',type=int);p.add_argument('--episodes',type=int,default=3);p.add_argument('--limit',type=int,default=1)
    p.add_argument('--max-tasks',type=int);p.add_argument('--device',default='cpu');p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--hidden',type=int,default=32)
    args=p.parse_args();random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    if args.episodes<1:raise ValueError('episodes must be positive')
    cfg=Config.load(args.config,args.server_m,seed=args.seed)
    train=select_instances(args.manifest,'train',[args.dataset],limit=args.limit)
    val=select_instances(args.manifest,'validation',[args.dataset],limit=args.limit)
    train_ids={str(i) for _,_,meta in train for i in meta['source_ids']};val_ids={str(i) for _,_,meta in val for i in meta['source_ids']}
    if train_ids&val_ids:raise ValueError('training/validation source IDs overlap')
    if args.max_tasks:
        if args.max_tasks<1:raise ValueError('max-tasks must be positive')
        train=[(p,a[:args.max_tasks],m) for p,a,m in train];val=[(p,a[:args.max_tasks],m) for p,a,m in val]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    cls=GATPolicy if args.algorithm=='gat_madrl' else PSNETPolicy
    policy=cls(cfg,hidden=args.hidden,device=args.device,training=True)
    if args.algorithm=='gat_madrl':
        critic=ValueNet(16*(len(cfg.capacities)+2),hidden_dim=args.hidden).to(args.device)
        opt=torch.optim.Adam(list(policy.actor.parameters())+list(critic.parameters()),lr=1e-4)
    else:
        aopts=[torch.optim.Adam(a.parameters(),lr=1e-4) for a in policy.actors]
        copts=[torch.optim.Adam(c.parameters(),lr=1e-4) for c in policy.critics]
    history=[];best=float('inf');saved=out/(args.algorithm+'.pt')
    for ep in range(args.episodes):
        policy.trace=[];data=train[ep%len(train)][1];result=Environment(data,cfg).run(policy);losses=[]
        if args.algorithm=='gat_madrl' and policy.trace:
            feats,masks,acts,logs=zip(*policy.trace)
            x=torch.as_tensor(np.stack(feats),device=args.device);mask=torch.as_tensor(np.stack(masks),device=args.device)
            act=torch.tensor(acts,device=args.device);old=torch.tensor(logs,device=args.device)
            # Terminal return is assigned to every prior action (gamma=1 finite episodic objective).
            returns=torch.full((len(acts),),-cost(result)/cfg.time_scale,device=args.device)
            with torch.no_grad():adv=returns-critic(x.flatten(1))
            for _ in range(2):
                logits=policy.actor(x).masked_fill(~mask,-1e9);dist=torch.distributions.Categorical(logits=logits)
                ratio=(dist.log_prob(act)-old).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*((critic(x.flatten(1))-returns)**2).mean()-.01*dist.entropy().mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(list(policy.actor.parameters())+list(critic.parameters()),1.);opt.step();losses.append(float(loss.detach()))
        elif args.algorithm=='psnet' and policy.trace:
            m=result['metrics'];penalty=10000*(m['unfinished']+m['infeasible'])
            costs=[((m['avg_response'] or 0)+penalty)/cfg.time_scale,(m['makespan']+penalty)/cfg.time_scale]
            for j in range(2):
                ll=torch.cat([t[j].reshape(-1) for t in policy.trace]);v=torch.cat([t[j+2].reshape(-1) for t in policy.trace])
                target=torch.full_like(v,costs[j]);aloss=((target-v.detach())*ll).mean();closs=((v-target)**2).mean()
                aopts[j].zero_grad();aloss.backward();torch.nn.utils.clip_grad_norm_(policy.actors[j].parameters(),1.);aopts[j].step()
                copts[j].zero_grad();closs.backward();torch.nn.utils.clip_grad_norm_(policy.critics[j].parameters(),1.);copts[j].step()
                losses += [float(aloss.detach()),float(closs.detach())]
        if not losses or not np.isfinite(losses).all():raise RuntimeError('no finite training update')
        # Reload independent inference object: no training traces and greedy decoding.
        temporary=out/'latest.pt';save_policy(policy,temporary,args.dataset)
        scores=[]
        for _,a,_ in val:
            candidate=load_policy(args.algorithm,cfg,temporary);scores.append(cost(Environment(a,cfg).run(candidate)))
        score=float(np.mean(scores))
        row=dict(episode=ep+1,train_cost=cost(result),validation_cost=score,losses=losses,actions=len(policy.trace));history.append(row)
        if score<best:
            best=score;save_policy(policy,saved,args.dataset,dict(selected_episode=ep+1,validation_cost=score,smoke_only=bool(args.max_tasks),seed=args.seed))
        print(json.dumps(row),flush=True)
    loaded=load_policy(args.algorithm,cfg,saved);replay=Environment(val[0][1],cfg).run(loaded)
    report=dict(status='passed',algorithm=args.algorithm,checkpoint=str(saved),smoke_only=bool(args.max_tasks),environment=cfg.dict(),
                history=history,reload_metrics=replay['metrics'],train_sources=[str(p) for p,_,_ in train],validation_sources=[str(p) for p,_,_ in val])
    (out/'training_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print('Saved',saved)

if __name__=='__main__':main()
