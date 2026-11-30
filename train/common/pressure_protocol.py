"""MOSS normal/CPU/memory exposure and validation protocol, without MOSS labels."""
from __future__ import annotations
import hashlib,json,random,sys
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
EC=ROOT/'benchmark/edge_cloud'
sys.path.insert(0,str(EC))
from simenv import Config
from simenv.instances import select_instances
from experiment1.pressure_probe import Monitor

VERSION='baseline-pressure-training-v1'
SCENARIOS=['normal','cpu','memory']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');temp.replace(path)
def scenario(tasks,cfg,name):
    if name not in SCENARIOS:raise ValueError('Unknown scenario')
    if name=='normal':return None
    span=float(np.max(tasks[:,4]));start=max(1,int(span/3));end=max(start+1,int(2*span/3))
    return dict(start=start,end=end,servers=list(range(min(2,len(cfg.capacities)))),
                resource=0 if name=='cpu' else 3,fraction=.7,window=max(1,int(span/12)))
def score(result,cfg):
    m=result['metrics']
    if m['unfinished'] or m['infeasible'] or m['rejected_actions']:
        raise RuntimeError('Unfinished/infeasible/rejected rollout: '+str(m))
    value=(m['avg_response']+m['avg_queue_wait']+.25*m['p95_response'])/cfg.time_scale
    if not np.isfinite(value):raise FloatingPointError('Invalid selection score')
    return float(value)
def exposure(env):
    return dict(requested=env.pressure,realized_background_area=env.background_area.tolist(),
                max_realized_fraction=max((float(np.max(np.asarray(h['background'])/env.cap)) for h in env.history),default=0.),
                injected=bool(np.any(env.background_area>1e-10)))
def prepare(manifest,dataset,sizes):
    data={}
    for split in ('train','validation'):
        rows=[]
        for n in sizes:
            found=select_instances(manifest,split,[dataset],task_n=n)
            if not found:raise ValueError('Missing '+split+' size '+str(n))
            for p,t,m in found:
                ids=list(map(str,m.get('source_ids',[])))
                if len(t)!=n or len(ids)!=n or len(set(ids))!=n:raise ValueError('Missing/duplicate source IDs or size mismatch: '+str(p))
                if not m.get('source_sha256'):raise ValueError('Missing source fingerprint: '+str(p))
                if t.ndim!=2 or t.shape[1]!=6 or not np.isfinite(t).all() or np.any(t[:,:5]<0) or np.any(t[:,5]<=0):
                    raise ValueError('Invalid task matrix: '+str(p))
                if abs(float(t[:,4].min()))>1e-9:raise ValueError('Task timestamps must start at zero')
            rows+=found
        data[split]=sorted(rows,key=lambda r:(len(r[1]),str(r[0])))
    tr,va=data['train'],data['validation']
    ids=lambda rows:{str(i) for _,_,m in rows for i in m['source_ids']}
    if ids(tr)&ids(va):raise ValueError(dataset+': train/validation source overlap')
    if len({m['source_sha256'] for _,_,m in tr+va})!=1:raise ValueError('Mixed source snapshots: '+dataset)
    return tr,va
def sources(rows):return [dict(path=str(p.resolve()),sha256=sha(p),task_n=len(t)) for p,t,_ in rows]
def choose_episode(ep,rows,sizes,scenarios):
    n=sizes[(ep-1)%len(sizes)]
    sc=scenarios[((ep-1)//len(sizes))%len(scenarios)]
    group=[r for r in rows if len(r[1])==n]
    return group[((ep-1)//(len(sizes)*len(scenarios)))%len(group)],sc
def small_validation(rows,sizes):return sum([[r for r in rows if len(r[1])==n][:1] for n in sizes],[])
def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu())
    if s['cuda'] is not None:torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])
@contextmanager
def isolated_rng():
    s=rng_state()
    try:yield
    finally:restore_rng(s)
def evaluate(backend,cfg,rows,scenarios,seed,path=None):
    groups={};details=[]
    with isolated_rng(),torch.no_grad():
        for p,t,_ in rows:
            for sc in scenarios:
                policy=backend.load_policy(path,seed) if path else backend.policy(seed)
                env=Monitor(t,cfg,scenario(t,cfg,sc));result=env.run(policy);v=score(result,cfg)
                groups.setdefault((len(t),sc),[]).append(v)
                details.append(dict(instance=str(p),task_n=len(t),scenario=sc,score=v,metrics=result['metrics'],pressure=exposure(env)))
                print('  validation N=%d %s score=%.6f'%(len(t),sc,v),flush=True)
    return dict(score=float(np.mean([np.mean(v) for v in groups.values()])),
                by_size_scenario={str(n)+'/'+s:float(np.mean(v)) for (n,s),v in groups.items()},instances=details)
def code_signature(algorithm):
    folders=[Path(__file__).parent,ROOT/'train'/(algorithm+'_edgecloud'),EC/'simenv',EC/'algorithms'/algorithm]
    paths=[p for f in folders for p in f.glob('*.py')]+[EC/'experiment1/pressure_probe.py']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}
