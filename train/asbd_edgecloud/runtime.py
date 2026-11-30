"""Project-local training utilities; never imports train/common."""
from __future__ import annotations
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];EC=ROOT/'benchmark/edge_cloud'
sys.path.insert(0,str(EC))
import numpy as np
import torch
from simenv import Config,Environment
from algorithms.asbd.online_policy import ASBDPolicy,Options,FORMAT,signature,digest,state_dim
from algorithms.asbd.td3 import TD3

def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');temp.replace(path)
def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)
def scenario(tasks,name):
    if name=='normal':return None
    if name not in ('cpu','memory'):raise ValueError(name)
    span=float(np.max(tasks[:,4]));start=max(1,int(span/3));end=max(start+1,int(2*span/3))
    return dict(start=start,end=end,servers=[0,1],resource=0 if name=='cpu' else 3,fraction=.7,window=max(1,int(span/12)))
def make_environment(tasks,cfg,name):
    if name=='normal':return Environment(tasks,cfg)
    from experiment1.pressure_probe import Monitor
    return Monitor(tasks,cfg,scenario(tasks,name))
def environment_hashes():
    files=sorted((EC/'simenv').glob('*.py'))+[EC/'experiment1/pressure_probe.py']
    return {str(p.relative_to(EC)).replace('\\','/'):digest(p) for p in files}
def code_hashes():return {p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
def source_rows(rows):return [dict(path=str(p),sha256=digest(p)) for p,_,_ in rows]
def export(agent,cfg,ds,opt,metadata):
    return dict(format=FORMAT,code_signature=signature(),environment_signature=cfg.signature(),dataset=ds,
                options=opt.dict(),actor={k:v.detach().cpu() for k,v in agent.actor.state_dict().items()},metadata=metadata)
def actor_cpu(agent):
    clone=TD3(agent.dim);clone.actor.load_state_dict({k:v.detach().cpu() for k,v in agent.actor.state_dict().items()});return clone

def rollout(tasks,cfg,ds,mode,agent=None,opt=None,noise=0.,rng=None,random_action=False,fixed=False,balance_weight=.02,gamma=1.,checkpoint=None,full=False):
    policy=ASBDPolicy(cfg,agent=agent,checkpoint=checkpoint,dataset=ds,options=opt,noise=noise,rng=rng,random_action=random_action,fixed=fixed)
    env=make_environment(tasks,cfg,mode);began=time.perf_counter();trans=[];last=None
    area=0.;wait_area=0.;last_cost=0.;n=len(tasks);controls=[]
    def cost():return (area+wait_area)/cfg.time_scale+n*balance_weight*float(np.var(policy.counts))/(n/5.)
    while not env.done():
        obs=env.observe();t=time.perf_counter();policy.on_tick(obs)
        env.policy_updates.append(dict(time=env.time,seconds=time.perf_counter()-t))
        if obs['pending']:
            t=time.perf_counter();actions=policy.decide(obs);elapsed=time.perf_counter()-t
            env.decisions.append(dict(time=env.time,pending=len(obs['pending']),seconds=elapsed))
            # Current counts already include the next action: prior transition must use
            # the count potential BEFORE this decision, captured in last_counts_cost.
            current_cost=(area+wait_area)/cfg.time_scale+last_counts_cost if last is not None else 0.
            if last is not None:
                s,a,when=last;trans.append((s,a,-(current_cost-last_cost),policy.selector_state.copy(),gamma**((env.time-when)/cfg.control_interval)))
            last_cost=current_cost;last=(policy.selector_state.copy(),policy.selector_action.copy(),float(env.time))
            last_counts_cost=n*balance_weight*float(np.var(policy.counts))/(n/5.)
            controls.append(policy.selector_action.tolist());env.apply(actions)
        outstanding=sum(r['arrival']<=env.time+1e-9 and r['status'] not in ('completed','infeasible','unfinished','future') for r in env.records)
        # Queue wait metric excludes network transit and execution; cloud queue included.
        waiting=sum(r['status'] in ('waiting','cloud_queue') for r in env.records)
        before=float(env.time);env.advance();dt=float(env.time)-before;area+=outstanding*dt;wait_area+=waiting*dt
    if last is not None:
        s,a,_=last;trans.append((s,a,-(cost()-last_cost),np.zeros_like(s),0.))
    result=env.result(time.perf_counter()-began);m=result['metrics']
    if any(m[k] for k in ('unfinished','infeasible','rejected_actions')):raise RuntimeError('invalid rollout '+str(m))
    if not np.isclose(area/n,m['avg_response'],rtol=1e-6,atol=1e-7):raise AssertionError('response integral mismatch')
    if not np.isclose(wait_area/n,m['avg_queue_wait'],rtol=1e-6,atol=1e-7):raise AssertionError('queue integral mismatch')
    if not np.isclose(float(np.var(policy.counts)),m['task_count_variance']):raise AssertionError('count ledger mismatch')
    if not np.isclose(sum(x[2] for x in trans),-cost(),rtol=1e-6,atol=1e-6):raise AssertionError('reward telescope mismatch')
    decision=np.array([x['seconds']*1000 for x in result['decisions']])
    m.update(decision_ms_p95=float(np.percentile(decision,95)),decision_ms_std=float(np.std(decision)),online_ms_per_task=(m['decision_ms_total']+m['policy_update_ms_total'])/n)
    if mode!='normal':
        from experiment1.pressure_probe import summarize_pressure
        result['pressure']=summarize_pressure(env,result)
    score=(m['avg_response']+m['avg_queue_wait']+.25*m['p95_response'])/cfg.time_scale+balance_weight*m['task_count_variance']/(n/5.)
    result.update(algorithm='asbd',dataset=ds,scenario=mode,options=policy.options.dict(),policy_stats=policy.stats,
        training_objective=cost()/n,validation_score=score,action_mean=np.mean(controls,0).tolist(),action_std=np.std(controls,0).tolist(),
        reward_sum=sum(x[2] for x in trans),integrated_response=area/n,integrated_queue_wait=wait_area/n,
        checkpoint_sha256=digest(checkpoint) if checkpoint else None,code_signature=signature(),environment_code=environment_hashes())
    if full:return result,trans
    return {k:v for k,v in result.items() if k not in ('tasks','events','decisions','policy_updates')},trans

def evaluate(rows,cfg,ds,agent,opt,scenarios,balance_weight,fixed=False):
    results=[];groups={}
    for p,tasks,meta in rows:
        for mode in scenarios:
            r,_=rollout(tasks,cfg,ds,mode,agent,opt,fixed=fixed,balance_weight=balance_weight)
            results.append(dict(instance=str(p),instance_sha256=digest(p),**r));groups.setdefault((len(tasks),mode),[]).append(r['validation_score'])
    return dict(score=float(np.mean([np.mean(x) for x in groups.values()])),instances=results)
