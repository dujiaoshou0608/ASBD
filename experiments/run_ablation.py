"""Google N3000, 10 disjoint instances, 5 frozen-policy variants, 3 timing repeats."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse,csv,gzip,hashlib,json,os,random,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EC=ROOT/'benchmark/edge_cloud'
DS='google_cluster_trace'
VARIANTS=['full','fixed_score','no_history','no_queue','no_balance_guard']
KEYS=['avg_response','task_count_variance','online_ms_per_task']
MODEL=EC/'algorithms/qatd3_moss/model'/DS/'qatd3_moss.pt'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def setup():
 sys.path.insert(0,str(EC))
 import numpy as np,torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 random.seed(2026);np.random.seed(2026);torch.manual_seed(2026)
 from simenv import Config,Environment
 from simenv.instances import load_instance
 return np,torch,Config,Environment,load_instance

def audit(a):
 np,torch,Config,Environment,load=setup()
 cfg=Config.load(a.config,seed=2026)
 f=read(MODEL.with_name('freeze.json'))
 from algorithms.qatd3_moss.online_policy import signature
 if sha(MODEL)!=f['checkpoint_sha256'] or signature()!=f['runtime_code']:raise ValueError('Frozen model/source mismatch')
 for k,h in f['environment_code'].items():
  if sha(EC/k)!=h:raise ValueError('Frozen environment changed: '+k)
 if cfg.signature()!=f['environment_signature'] or cfg.horizon is not None:raise ValueError('Frozen config mismatch')
 manifest=Path(a.manifest).resolve();ref=read(a.reference_manifest);d=read(manifest)
 if d['status']!='ok' or ref['status']!='ok':raise ValueError('Incomplete manifest')
 ds=next(x for x in d['datasets'] if x['dataset']==DS);old=next(x for x in ref['datasets'] if x['dataset']==DS)
 for k in ('source_sha256','source_rows','splits'):
  if ds[k]!=old[k]:raise ValueError('Source/split changed: '+k)
 candidates=[]
 for e in d['files']:
  if (e['dataset'],e['split'],e['task_n'])!=(DS,'test',3000):continue
  p=(manifest.parent/e['path']).resolve()
  if manifest.parent not in p.parents or sha(p)!=e['file_sha256']:raise ValueError('Instance path/hash mismatch')
  t,m=load(p);lo,hi=ds['splits']['test']['row_range']
  if len(t)!=3000 or m['dataset']!=DS or m['split']!='test' or m['source_sha256']!=ds['source_sha256']:raise ValueError('Instance metadata mismatch')
  if not lo<=m['window_offset']<=hi-3000 or len(set(m['source_ids']))!=3000:raise ValueError('Invalid source IDs/split')
  candidates.append((m['window_offset'],p,m))
 # Equal-length intervals: earliest-finish greedy maximizes disjoint candidate count.
 pool=[];used=set()
 for off,p,m in sorted(candidates,key=lambda x:(x[0],str(x[1]))):
  ids=set(m['source_ids'])
  if not used.intersection(ids):pool.append((p,m));used.update(ids)
 if len(pool)<10:raise ValueError('Fewer than 10 disjoint instances; do not silently use overlapping windows')
 chosen=[pool[int(i)] for i in np.linspace(0,len(pool)-1,10,dtype=int)]
 scales=[tuple(json.dumps(m[k],sort_keys=True) for k in ('timestamp_scale','duration_scale','resource_scale')) for p,m in chosen]
 if len(set(scales))!=1:raise ValueError('Inconsistent scaling')
 paths=[p for p,m in chosen]
 required=paths+[manifest,Path(a.reference_manifest).resolve(),Path(a.config).resolve(),MODEL,MODEL.with_name('freeze.json'),Path(__file__),ROOT/'experiments/ablation_policy.py']
 required+=list((EC/'algorithms/qatd3_moss').glob('*.py'))+[EC/k for k in f['environment_code']]
 fingerprints={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in required}
 plan=dict(version=1,dataset=DS,n=3000,instances=[str(p.relative_to(ROOT)).replace('\\','/') for p in paths],variants=VARIANTS,repeats=3,runs=150,seed=2026,
  unique_source_tasks=30000,max_pair_overlap=0,selection='earliest-offset disjoint greedy, evenly spaced 10; no performance selection',
  inference_only=True,retraining=False,weights='fixed_score: four weights equal to 1 (not tuned)',
  no_queue_scope='remaining-work vector, cloud lane wait/inflight/queued features and workload score; retain pending-task and active-count features and completion prediction',
  timing='CPU 1 thread, sequential fresh subprocess, 3 identical-seed timing repeats; includes on_tick+decide; excludes load and serialization; no warmup',
  statistics='within-instance mean then 10-instance mean and sample SD; paired differences; temporal dependence still possible',
  software=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__),fingerprints=fingerprints)
 return plan,cfg,paths

def policy(cfg,v):
 from experiments.ablation_policy import QATD3MOSSPolicy
 p=QATD3MOSSPolicy(cfg,checkpoint=MODEL,dataset=DS,ablation=v)
 p.agent.actor.eval();p.agent.actor.requires_grad_(False)
 return p

def validate(raw,n):
 import numpy as np
 m=raw['metrics'];rs=raw['tasks']
 if len(rs)!=n or len({r['id'] for r in rs})!=n or any(r['status']!='completed' for r in rs):raise ValueError('Tasks not all completed')
 if any(m[k] for k in ('unfinished','infeasible','rejected_actions')):raise ValueError('Invalid run: '+str(m))
 response=np.mean([r['finish']-r['arrival'] for r in rs]);counts=[sum(r['target']==s for r in rs) for s in range(5)]
 if not np.isclose(response,m['avg_response']) or not np.isclose(np.var(counts),m['task_count_variance']):raise ValueError('Metric reconstruction mismatch')
 timing=1000*sum(d['seconds'] for d in raw['decisions']);updates=1000*sum(d['seconds'] for d in raw['policy_updates'])
 if not np.isclose(timing,m['decision_ms_total']) or not np.isclose(updates,m['policy_update_ms_total']):raise ValueError('Timing ledger mismatch')
 m['online_ms_per_task']=(timing+updates)/n
 if not all(np.isfinite(m[k]) for k in KEYS):raise ValueError('Nonfinite metric')
 return m

def trajectory(raw):return hashlib.sha256(json.dumps(raw['tasks'],sort_keys=True,allow_nan=False).encode()).hexdigest()
def worker(a):
 np,torch,Config,Environment,load=setup();cfg=Config.load(a.config,seed=2026)
 tasks,meta=load(a.instance)
 if len(tasks)!=3000 or meta['dataset']!=DS or meta['split']!='test':raise ValueError('Wrong test input')
 p=policy(cfg,a.worker);before=sha(MODEL)
 with torch.no_grad():raw=Environment(tasks,cfg).run(p)
 m=validate(raw,3000)
 if sha(MODEL)!=before:raise ValueError('Checkpoint modified')
 raw.update(variant=a.worker,instance=Path(a.instance).name,repeat=a.repeat,scenario='normal',policy_stats=p.stats,options=p.options.dict(),checkpoint_sha256=before)
 stem=a.worker+'_'+Path(a.instance).stem+'_rep'+str(a.repeat);out=Path(a.out)
 dest=out/(stem+'.json.gz');tmp=dest.with_suffix('.tmp')
 with gzip.open(tmp,'wt',encoding='utf8') as z:json.dump(raw,z,allow_nan=False)
 tmp.replace(dest)
 write(out/(stem+'.json'),dict(variant=a.worker,instance=Path(a.instance).name,repeat=a.repeat,metrics=m,raw_sha256=sha(dest),trajectory_sha256=trajectory(raw),instance_sha256=sha(a.instance),checkpoint_sha256=before,policy_stats=p.stats))
 print('RUN PASS '+stem,flush=True)

def preflight(cfg,paths):
 import copy,numpy as np,torch
 from simenv import Environment
 from simenv.instances import load_instance
 from algorithms.qatd3_moss.online_policy import QATD3MOSSPolicy as Original
 tasks,_=load_instance(paths[0]);tiny=tasks[:32].copy();tiny[:,4]-=tiny[:,4].min()
 # Real sampled tasks: exact trajectory equality, not just matching aggregate means.
 with torch.no_grad():
  orig=Environment(tiny,cfg).run(Original(cfg,checkpoint=MODEL,dataset=DS));validate(orig,32)
  full=Environment(tiny,cfg).run(policy(cfg,'full'));validate(full,32)
  if orig['tasks']!=full['tasks']:raise AssertionError('Full trajectory differs from original')
  for v in VARIANTS:
   p=policy(cfg,v);raw=Environment(tiny,cfg).run(p);validate(raw,32)
   if v=='fixed_score' and p.stats['actor_calls']!=0:raise AssertionError('Fixed actor still called')
   if v=='no_history' and np.any(p.pressure.virtual_queues):raise AssertionError('History accumulated')
   if v=='no_balance_guard' and p.stats['guard_filtered']!=0:raise AssertionError('Guard still active')
 # Adversarial observation exercises high usage, residual work and cloud backlog.
 obs=Environment(np.array([[.1,.1,.1,.1,0.,10.]]),cfg).observe()
 obs['usage']=np.full((5,4),.8);obs['active']=[]
 for v in VARIANTS:
  p=policy(cfg,v);p.on_tick(copy.deepcopy(obs));later=copy.deepcopy(obs);later['time']=10.;p.on_tick(later)
  p.lanes[:]=100.;p.cloud_jobs=[(30.,40.,100.)]
  later['active']=[dict(target=0,start=0.,duration=100.,resources=[.1]*4)]
  state,cal,work=p.context(later);per=state[:75].reshape(5,15)
  if v=='no_history':assert np.all(per[:,4:8]==0)
  elif v=='full':assert np.any(per[:,4:8]>0)
  if v=='no_queue':assert np.all(work==0) and np.all(per[:,8:12]==0) and np.all(state[75:79]==0)
  if v=='full':assert np.any(work>0) and np.any(state[75:79]>0)
 # Fixed and disabled queue weights must not react to remaining-work-only perturbations.
 p=policy(cfg,'no_queue');assert not p.options.queue_features
 p.counts[:]=[100,0,0,0,0];assert p.options.balance_guard
 plain=Environment(np.array([[.1,.1,.1,.1,0.,10.],[.1,.1,.1,.1,0.,10.]]),cfg).observe()
 guarded=policy(cfg,'full');unguarded=policy(cfg,'no_balance_guard')
 for pol in (guarded,unguarded):
  pol.counts[:]=[100,0,0,0,0];pol.decide(copy.deepcopy(plain))
 assert guarded.stats['guard_filtered']>0 and unguarded.stats['guard_filtered']==0
 clean=policy(cfg,'no_queue');poison=policy(cfg,'no_queue');original_context=poison.context
 def poisoned_context(ob):
  state,cals,work=original_context(ob);work[0,:]=1e12
  return state,cals,work
 poison.context=poisoned_context
 assert clean.decide(copy.deepcopy(plain))==poison.decide(copy.deepcopy(plain))
 assert np.all(clean.selector_state[:75].reshape(5,15)[:,8:12]==0)
 print('PREFLIGHT PASS: original/full exact trajectory, 5 variants, feature masks, freeze, 10 disjoint inputs. Formal runs: 150.',flush=True)
 return dict(status='passed',sample_tasks=32,original_full_trajectory_equal=True,variants=VARIANTS)

def csvwrite(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as z:
  w=csv.DictWriter(z,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(out,plan):
 import numpy as np
 rr=[read(out/(v+'_'+Path(p).stem+'_rep'+str(r)+'.json')) for p in plan['instances'] for v in VARIANTS for r in range(3)]
 pi=[]
 for v in VARIANTS:
  for p in plan['instances']:
   rows=[r for r in rr if r['variant']==v and r['instance']==Path(p).name]
   if len(set(r['trajectory_sha256'] for r in rows))!=1:raise ValueError('Timing repeats have different trajectories: '+v+' '+p)
   pi.append(dict(variant=v,instance=Path(p).name,**{k:float(np.mean([r['metrics'][k] for r in rows])) for k in KEYS+['cloud_ratio','avg_queue_wait','p95_response']}))
 summary=[];paired=[]
 for v in VARIANTS:
  rows=[r for r in pi if r['variant']==v];line=dict(variant=v,n_instances=10,repeats=3)
  for k in KEYS:
   x=np.array([r[k] for r in rows]);line[k+'_mean']=float(x.mean());line[k+'_sd']=float(x.std(ddof=1))
  summary.append(line)
  if v!='full':
   for row in rows:
    base=next(r for r in pi if r['variant']=='full' and r['instance']==row['instance'])
    paired.append(dict(variant=v,instance=row['instance'],**{k+'_ablated_minus_full':row[k]-base[k] for k in KEYS}))
 csvwrite(out/'main_summary.csv',summary);csvwrite(out/'per_instance.csv',pi);csvwrite(out/'paired_differences.csv',paired)
 csvwrite(out/'per_run.csv',[dict(variant=r['variant'],instance=r['instance'],repeat=r['repeat'],**{k:r['metrics'][k] for k in KEYS}) for r in rr])
 write(out/'completion_report.json',dict(status='completed',runs=150,trajectory_repeat_check=True,summary=summary))
 with zipfile.ZipFile(out.with_name(out.name+'_feedback.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.iterdir()):
   if p.suffix in ('.json','.csv'):z.write(p,p.name)
 print('COMPLETE: '+str(out.with_name(out.name+'_feedback.zip')),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--manifest',default='datasets/exp1/manifest.json')
 p.add_argument('--reference-manifest',default='datasets/standard/manifest.json')
 p.add_argument('--config',default='train/config.json');p.add_argument('--out',default='results/ablation')
 p.add_argument('--preflight',action='store_true');p.add_argument('--resume',action='store_true')
 p.add_argument('--worker',choices=VARIANTS,help=argparse.SUPPRESS);p.add_argument('--instance',help=argparse.SUPPRESS);p.add_argument('--repeat',type=int,choices=range(3),default=0,help=argparse.SUPPRESS)
 a=p.parse_args();os.chdir(ROOT)
 if a.worker:return worker(a)
 plan,cfg,paths=audit(a);out=Path(a.out).resolve()
 print('Selected: '+', '.join(p.stem for p in paths),flush=True)
 report=preflight(cfg,paths)
 if a.preflight:
  write(ROOT/'results/ablation_preflight.json',dict(**report,plan=plan));return
 if out.exists():
  if not a.resume:raise FileExistsError('Output exists; use --resume')
  if read(out/'plan.json')!=plan:raise ValueError('Resume fingerprints/software/config differ; keep old results, use new output')
 else:out.mkdir(parents=True);write(out/'plan.json',plan)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='2026')
 count=0
 for i,path in enumerate(paths):
  for rep in range(3):
   shift=(i*3+rep)%5
   for v in VARIANTS[shift:]+VARIANTS[:shift]:
    stem=v+'_'+path.stem+'_rep'+str(rep);receipt=out/(stem+'.json');raw=out/(stem+'.json.gz')
    if a.resume and receipt.exists() and raw.exists():
     r=read(receipt)
     if (r['variant'],r['instance'],r['repeat'],r['instance_sha256'],r['checkpoint_sha256'])!=(v,path.name,rep,sha(path),sha(MODEL)) or r['raw_sha256']!=sha(raw):raise ValueError('Resume result corrupt: '+stem)
     with gzip.open(raw,'rt',encoding='utf8') as z:data=json.load(z)
     m=validate(data,3000)
     if trajectory(data)!=r['trajectory_sha256'] or any(m[k]!=r['metrics'][k] for k in KEYS):raise ValueError('Resume metric mismatch')
     print('SKIP VERIFIED '+stem,flush=True)
    else:
     print('RUN '+str(count+1)+'/150 '+stem,flush=True)
     subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',v,'--instance',str(path),'--repeat',str(rep),'--config',str(Path(a.config).resolve()),'--out',str(out)],check=True,env=env,cwd=ROOT)
    count+=1
 for k,h in plan['fingerprints'].items():
  if sha(ROOT/k)!=h:raise ValueError('Input changed during run: '+k)
 summarize(out,plan)
if __name__=='__main__':main()
