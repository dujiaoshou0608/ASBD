from pathlib import Path
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmark/edge_cloud'))
sys.path.insert(0,str(ROOT/'train/common'))
import numpy as np
import torch
import pressure_protocol as pp
from algorithms.sac.agent import Learner,Policy,transitions,save_policy,make_policy

def runtime_config(path,seed):
    cfg=pp.Config.load(path,seed=seed)
    if len(cfg.capacities)!=5 or cfg.horizon is not None:
        raise ValueError('Requires five edge servers, no explicit horizon (FDEdge v1 contract)')
    if cfg.observation_delay or cfg.observation_noise or cfg.observation_missing:
        raise ValueError('This adapter requires exact current telemetry')
    return cfg

def code_hashes():
    paths=list((ROOT/'train/common').glob('*.py'))+list((ROOT/'train/sac_edgecloud').glob('*.py'))
    paths+=list((ROOT/'benchmark/edge_cloud/algorithms/sac').glob('*.py'))
    paths+=list((ROOT/'benchmark/edge_cloud/simenv').glob('*.py'))
    paths+=[ROOT/'benchmark/edge_cloud/experiment1/pressure_probe.py']
    return {p.relative_to(ROOT).as_posix():pp.sha(p) for p in sorted(paths)}

def evaluate(cfg,rows,scenarios,seed,dataset,actor=None,path=None,device='cpu',full=False):
    groups={};details=[]
    with pp.isolated_rng(),torch.no_grad():
        for source,tasks,meta in rows:
            for sc in scenarios:
                torch.manual_seed(seed)
                policy=make_policy(cfg,path,dataset,seed,device) if path else Policy(cfg,actor,seed,device,dataset=dataset)
                env=pp.Monitor(tasks,cfg,pp.scenario(tasks,cfg,sc))
                result=env.run(policy);score=pp.score(result,cfg)
                m=result['metrics'];times=np.asarray([d['seconds']*1000 for d in result['decisions']])
                m.update(decision_ms_p95=float(np.percentile(times,95)),decision_ms_std=float(np.std(times,ddof=0)),
                    decision_ms_std_sample=float(np.std(times,ddof=1)) if len(times)>1 else None,
                    online_ms_per_task=(m['decision_ms_total']+m['policy_update_ms_total'])/m['task_count'])
                row=dict(instance=str(source),task_n=len(tasks),scenario=sc,score=score,metrics=m,
                         pressure=pp.exposure(env),input_sha256=pp.sha(source))
                if full:
                    _,reward_trace=transitions(policy,result)
                    row.update(decisions=result['decisions'],tasks=result['tasks'],policy_updates=result['policy_updates'],
                               history=env.history,reward_trace=reward_trace)
                details.append(row);groups.setdefault((len(tasks),sc),[]).append(score)
                print('evaluation %s N=%d %s score=%.6f'%(dataset,len(tasks),sc,score),flush=True)
    return dict(score=float(np.mean([np.mean(v) for v in groups.values()])),instances=details)
