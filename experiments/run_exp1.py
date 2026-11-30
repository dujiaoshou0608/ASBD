"""Seven policies, selected dataset N3000, 30 windows x 3 repeats; no training."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse, csv, gzip, hashlib, importlib, json, os, random, subprocess, sys, zipfile
from pathlib import Path
import numpy as np

ALGS=['fcfs','pso','psnet','gat_madrl','fdedge','sac','asbd']
DS='alibaba_cluster_trace'
ROOT=Path(__file__).resolve().parents[1]
EC=ROOT/'benchmark/edge_cloud'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def model(a):
 if a == 'asbd': a = 'qatd3_moss'
 return EC/'algorithms'/a/'model'/DS/('psnet.ckpt' if a=='psnet' else a+'.pt')
def boot():
 sys.path.insert(0,str(EC));sys.path.insert(0,str(ROOT/'train/common'))
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from simenv import Config,Environment
 from simenv.instances import load_instance
 return torch,Config,Environment,load_instance

def policy(a,cfg,seed):
 if a=='pso':
  from algorithms.pso.online_adapter import PSOPermutationPolicy
  return PSOPermutationPolicy(cfg,seed=seed)
 if a=='fcfs':
  from algorithms.fcfs.main import make_policy
  return make_policy(cfg)
 if a=='psnet':
  from algorithms.psnet.online_adapter import TrainedPSNETPolicy
  return TrainedPSNETPolicy(cfg,model(a),seed=seed)
 if a=='gat_madrl':
  from algorithms.gat_madrl.cloud_agent import load_policy
  return load_policy(cfg,model(a),dataset=DS,device='cpu')
 return importlib.import_module('algorithms.'+a+'.agent').make_policy(cfg,checkpoint=model(a),dataset=DS,seed=seed,device='cpu')

def qat_runtime():
 sys.path.insert(0,str(ROOT/'train/qatd3_moss_edgecloud'))
 import runtime as rt
 f=read(model('asbd').with_name('freeze.json'))
 if (f['checkpoint_sha256']!=sha(model('asbd')) or f['environment_code']!=rt.environment_hashes()
     or f['runtime_code']!=rt.signature() or f['contract']['train_code']!=rt.code_hashes() or f['dataset']!=DS):
  raise ValueError('QATD3 freeze verification failed; do not regenerate freeze to bypass this check')
 return rt,f

def verify_pressure(a):
 if a not in ('psnet','gat_madrl'):return
 p=model(a);side=p.with_suffix(p.suffix+'.pressure.json')
 s=read(side)
 if s['sha256']!=sha(p):raise ValueError('Pressure-trained checkpoint differs from import record: '+a)
 # This is the existing import sidecar; never fall back to old/untrained weights.


def metrics(raw, expected=3000):
 """Exact event-sweep of reserved CPU in fixed_duration, normal scenario."""
 cfg=raw['config'];rs=raw['tasks'];m=dict(raw['metrics']);cap=np.array(cfg['capacities'],float)
 if cfg['service_model']!='fixed_duration' or len(cap)!=5:raise ValueError('Requires fixed_duration, five edges')
 if len(rs)!=expected or len({r['id'] for r in rs})!=expected:raise ValueError('Task count/IDs mismatch')
 if any(r['status']!='completed' for r in rs) or any(m[k] for k in ('unfinished','infeasible','rejected_actions')):raise ValueError('Incomplete/rejected run')
 if raw.get('scenario','normal')!='normal':raise ValueError('No pressure allowed')
 start=min(float(r['arrival']) for r in rs);H=max(float(r['arrival']) for r in rs)
 end=max(float(r['finish']) for r in rs)
 if not (0<=start<H<=end):raise ValueError('Invalid time span')
 changes={0.:np.zeros(5),H:np.zeros(5),end:np.zeros(5)};counts=np.zeros(5)
 for r in rs:
  b,e=float(r['start']),float(r['finish'])
  if not (float(r['arrival'])<=b<=e) or not np.isfinite([b,e]).all():raise ValueError('Invalid task times')
  target=r['target']
  if target=='cloud':continue
  if not isinstance(target,int) or not 0<=target<5:raise ValueError('Invalid server')
  counts[target]+=1;cpu=float(r['resources'][0])
  if not np.isfinite(cpu) or cpu<0:raise ValueError('Invalid CPU demand')
  changes.setdefault(b,np.zeros(5))[target]+=cpu
  changes.setdefault(e,np.zeros(5))[target]-=cpu
 usage=np.zeros(5);area=np.zeros(5);imb=0.;last=0.
 for t,delta in sorted(changes.items()):
  dt=t-last;u=usage/cap[:,0]
  if np.min(u)<-1e-7 or np.max(u)>1+1e-7:raise ValueError('Reconstructed CPU exceeds capacity')
  area+=usage*dt
  imb+=float(np.std(u,ddof=0))*max(0.,min(t,H)-min(last,H))
  usage+=delta;last=t
 if not np.allclose(usage,0,atol=1e-7):raise ValueError('Unbalanced start/finish events')
 # Independent reconstruction must agree with the simulator's resource integral.
 obs=float(m['observation_end'])
 original=np.array(m['per_server_resource_utilization'])[:,0]
 if not np.allclose(area/cap[:,0]/obs,original,atol=1e-7,rtol=1e-6):raise ValueError('CPU integral disagrees with simulator')
 if not np.isclose(np.var(counts),m['task_count_variance']):raise ValueError('Count variance mismatch')
 samples=np.array([float(d['seconds'])*1000 for d in raw['decisions']])
 if not len(samples) or not np.isfinite(samples).all() or np.any(samples<0):raise ValueError('Invalid timings')
 if len(samples)!=m['decision_calls'] or not np.isclose(samples.sum(),m['decision_ms_total']):raise ValueError('Timing ledger mismatch')
 m.update(cpu_imbalance_time_mean=imb/H,throughput_tasks_per_sim_unit=expected/(end-start),
          cpu_window_start=0.,cpu_window_end=H,throughput_window_start=start,throughput_window_end=end,
          decision_ms_p95=float(np.percentile(samples,95)),decision_ms_std=float(np.std(samples,ddof=0)),
          online_ms_per_task=(m['decision_ms_total']+m['policy_update_ms_total'])/expected)
 return m

def worker(a):
 torch,Config,Environment,load_instance=boot()
 cfg=Config.load(a.config,seed=2026);alg=a.worker;idx=int(Path(a.instance).stem[-3:])
 # One paired seed for all algorithms for each instance/repeat.
 seed=int(np.random.SeedSequence([2026,idx,a.repeat]).generate_state(1)[0])
 cfg=Config(**dict(cfg.dict(),seed=seed))
 if len(cfg.capacities)!=5 or cfg.horizon is not None or cfg.service_model!='fixed_duration':raise ValueError('Experiment config mismatch')
 tasks,meta=load_instance(a.instance)
 if len(tasks)!=3000 or meta['dataset']!=DS or meta['split']!='test':raise ValueError('Wrong test instance')
 if not 0<=idx<30:raise ValueError('Expected R000 through R029')
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 verify_pressure(alg)
 if alg=='asbd':
  rt,f=qat_runtime()
  # Construct once during preflight so checkpoint/config incompatibility fails early.
  pol=rt.QATD3MOSSPolicy(cfg,checkpoint=model(alg),dataset=DS)
 else:pol=policy(alg,cfg,seed)
 if a.check:
  print('PREFLIGHT PASS '+alg,flush=True);return
 before=sha(model(alg)) if alg not in ('fcfs','pso') else None
 if alg=='asbd':
  raw,_=rt.rollout(tasks,cfg,DS,'normal',checkpoint=model(alg),balance_weight=f['contract']['args']['balance_weight'],full=True)
 else:
  if alg=='fdedge':torch.manual_seed(seed)
  with torch.no_grad():raw=Environment(tasks,cfg).run(pol)
 if alg not in ('fcfs','pso') and sha(model(alg))!=before:raise ValueError('Checkpoint changed')
 raw.update(algorithm=alg,dataset=DS,scenario='normal',evaluation_seed=seed,instance_sha256=sha(a.instance),checkpoint_sha256=before)
 for row,task in zip(sorted(raw['tasks'],key=lambda r:r['id']),tasks):
  if not np.allclose(row['resources']+[row['arrival'],row['duration']],task,rtol=0,atol=1e-10):raise ValueError('Task records differ from original input')
 result=metrics(raw)
 stem=alg+'_'+Path(a.instance).stem+'_rep%d'%a.repeat;out=Path(a.out)
 with gzip.open(out/(stem+'.json.gz'),'wt',encoding='utf8') as f:json.dump(raw,f,ensure_ascii=False,allow_nan=False)
 write(out/(stem+'.json'),dict(algorithm=alg,instance=Path(a.instance).stem,repeat=a.repeat,seed=seed,metrics=result,
        instance_sha256=sha(a.instance),checkpoint_sha256=before))
 print('RUN PASS '+stem,flush=True)

def csvwrite(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

GROUPS={'table1_quality':['avg_response','p95_response','avg_queue_wait'],
 'table2_overhead':['decision_ms_mean','decision_ms_p95','decision_ms_std','online_ms_per_task'],
 'table3_balance_efficiency':['task_count_variance','cpu_imbalance_time_mean','throughput_tasks_per_sim_unit']}
KEYS=[k for ks in GROUPS.values() for k in ks]

def audit_instances(manifest,reference):
 d=read(manifest);old=read(reference)
 if d['status']!='ok' or old['status']!='ok':raise ValueError('Manifest not complete')
 new_ds=next(x for x in d['datasets'] if x['dataset']==DS)
 old_ds=next(x for x in old['datasets'] if x['dataset']==DS)
 for key in ('source_sha256','source_rows','splits'):
  if new_ds[key]!=old_ds[key]:raise ValueError('Database/source split changed: '+key)
 entries=sorted([f for f in d['files'] if f['dataset']==DS and f['split']=='test' and f['task_n']==3000],key=lambda f:f['run_index'])
 if [f['run_index'] for f in entries]!=list(range(30)):raise ValueError('Need exactly 30 test windows R000-R029')
 from simenv.instances import load_instance
 paths=[];ids=[];digests=[];scales=[]
 for f in entries:
  path=(manifest.parent/f['path']).resolve()
  if manifest.parent.resolve() not in path.parents:raise ValueError('Unsafe manifest path')
  if sha(path)!=f['file_sha256']:raise ValueError('File checksum mismatch')
  tasks,m=load_instance(path)
  if len(tasks)!=3000 or m['split']!='test' or m['dataset']!=DS or m['source_sha256']!=new_ds['source_sha256']:raise ValueError('Wrong task source')
  lo,hi=new_ds['splits']['test']['row_range']
  if not lo<=m['window_offset']<=hi-3000:raise ValueError('Window outside test partition')
  ids.append(set(m['source_ids']));digests.append(m['sha256']);paths.append(path)
  scales.append([m[k] for k in ('timestamp_scale','duration_scale','resource_scale')])
 if len(set(digests))!=30:raise ValueError('Duplicated task windows')
 old_files=[f for f in old['files'] if f['dataset']==DS and f['split']=='test']
 if not old_files:raise ValueError('Reference manifest has no test instance for '+DS)
 old_f=sorted(old_files,key=lambda f:(f['task_n']!=3000,f['run_index']))[0]
 _,old_meta=load_instance(reference.parent/old_f['path'])
 expected=[old_meta[k] for k in ('timestamp_scale','duration_scale','resource_scale')]
 if any(s!=expected for s in scales):raise ValueError('Task scaling differs from original experiment')
 overlaps=[len(ids[i]&ids[j])/3000 for i in range(30) for j in range(i+1,30)]
 return paths,dict(unique_source_tasks=len(set.union(*ids)),max_pair_overlap_fraction=max(overlaps),mean_pair_overlap_fraction=float(np.mean(overlaps)),independent_windows_claimed=False)

def summarize(out,paths):
 rows=[read(out/(alg+'_'+p.stem+'_rep%d.json'%rep)) for alg in ALGS for p in paths for rep in range(3)]
 per_instance=[]
 for alg in ALGS:
  for p in paths:
   rr=[r for r in rows if r['algorithm']==alg and r['instance']==p.stem]
   if sorted(r['repeat'] for r in rr)!=[0,1,2]:raise ValueError('Missing repeats')
   line=dict(algorithm=alg,instance=p.stem,repeats=3)
   for key in KEYS:
    v=np.array([r['metrics'][key] for r in rr]);line[key]=float(v.mean());line[key+'_repeat_sd']=float(v.std(ddof=1))
   per_instance.append(line)
 tables={}
 for name,keys in GROUPS.items():
  table=[]
  for alg in ALGS:
   rr=[r for r in per_instance if r['algorithm']==alg];line=dict(algorithm=alg,n_instances=30,repeats_per_instance=3)
   for key in keys:
    v=np.array([r[key] for r in rr]);line[key+'_mean']=float(v.mean());line[key+'_sd']=float(v.std(ddof=1))
   table.append(line)
  csvwrite(out/(name+'.csv'),table);tables[name]=table
 csvwrite(out/'per_instance.csv',per_instance)
 csvwrite(out/'per_run.csv',[dict(algorithm=r['algorithm'],instance=r['instance'],repeat=r['repeat'],seed=r['seed'],**{k:r['metrics'][k] for k in KEYS}) for r in rows])
 return tables

def main():
 global DS
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--dataset',required=True,choices=['eua_dataset','google_cluster_trace','alibaba_cluster_trace'])
 p.add_argument('--config',default='train/config.json')
 p.add_argument('--manifest',default='datasets/exp1/manifest.json')
 p.add_argument('--reference-manifest',default='datasets/standard/manifest.json')
 p.add_argument('--out',help='Default: results/exp1/<dataset>')
 p.add_argument('--preflight',action='store_true');p.add_argument('--resume',action='store_true')
 p.add_argument('--worker',choices=ALGS,help=argparse.SUPPRESS)
 p.add_argument('--instance',help=argparse.SUPPRESS);p.add_argument('--repeat',type=int,choices=range(3),default=0,help=argparse.SUPPRESS)
 p.add_argument('--check',action='store_true',help=argparse.SUPPRESS)
 a=p.parse_args();DS=a.dataset;os.chdir(ROOT)
 if a.out is None:a.out=str(ROOT/'results/exp1'/DS)
 if a.worker:return worker(a)
 sys.path.insert(0,str(EC))
 manifest=Path(a.manifest).resolve();reference=Path(a.reference_manifest).resolve()
 paths,overlap=audit_instances(manifest,reference)
 required=paths+[Path(a.config).resolve(),manifest,reference,EC/'algorithms/fcfs/main.py',EC/'algorithms/pso/online_adapter.py']
 required += [model(x) for x in ALGS if x not in ('fcfs','pso')]
 required += [model('asbd').with_name('freeze.json')]+[model(x).with_suffix(model(x).suffix+'.pressure.json') for x in ('psnet','gat_madrl')]
 for x in required:
  if not x.is_file():raise FileNotFoundError(x)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='2026')
 def call(alg,path,rep=0,check=False):
  cmd=[sys.executable,str(Path(__file__).resolve()),'--dataset',DS,'--manifest',str(manifest),'--reference-manifest',str(reference),'--worker',alg,'--instance',str(path),'--repeat',str(rep),'--config',str(Path(a.config).resolve()),'--out',str(Path(a.out).resolve())]
  if check:cmd+=['--check']
  subprocess.run(cmd,check=True,env=env,cwd=ROOT)
 for alg in ALGS:call(alg,paths[0],check=True)
 print('PREFLIGHT PASS: 30 windows x 3 repeats x 7 algorithms = 630 runs; overlap='+json.dumps(overlap),flush=True)
 if a.preflight:return
 out=Path(a.out)
 code={str(x.relative_to(ROOT)):sha(x) for folder in [EC/'simenv',EC/'algorithms/fcfs',*(EC/'algorithms'/('qatd3_moss' if x == 'asbd' else x) for x in ALGS),ROOT/'train/qatd3_moss_edgecloud'] if folder.exists() for x in folder.rglob('*.py')}
 hashes={str(x.resolve()):sha(x) for x in required}
 plan=dict(algorithms=ALGS,dataset=DS,task_count=3000,edge_servers=5,instances=30,repeats_per_instance=3,scenario='normal',config=read(a.config),fingerprints=hashes,code_sha256=code,script_sha256=sha(__file__),overlap=overlap,
 seed='numpy SeedSequence([2026,instance_index,repeat_index]); paired across algorithms; config and Python/NumPy/PyTorch seeds set',
 timing='CPU single thread; subprocess per run; existing timing; no new warmup; exclude loading/postprocessing; sequential rotated algorithm order',
 aggregation='average 3 repeats within each instance; report mean and sample SD ddof=1 of 30 instance means; overlapping windows are not fully independent',
 cpu_imbalance='time mean population SD across five normalized reserved CPU occupancies over [0,last arrival)',
 throughput='completed edge+cloud tasks/(last finish-first arrival); tasks/simulation unit')
 if out.exists():
  if not a.resume:raise FileExistsError('Use --resume for interrupted runs, or a fresh --out')
  if read(out/'plan.json')!=plan:raise ValueError('Resume plan/code/config/input/model changed; do not mix batches')
 else:
  out.mkdir(parents=True);write(out/'plan.json',plan)
 completed=0
 for i,path in enumerate(paths):
  for rep in range(3):
   offset=(i*3+rep)%len(ALGS);order=ALGS[offset:]+ALGS[:offset]
   for alg in order:
    stem=alg+'_'+path.stem+'_rep%d'%rep;record=out/(stem+'.json');rawfile=out/(stem+'.json.gz')
    if a.resume and record.exists() and rawfile.exists():
     r=read(record)
     if (r['algorithm'],r['instance'],r['repeat'],r['instance_sha256'])!=(alg,path.stem,rep,sha(path)):raise ValueError('Resume result mismatch')
     with gzip.open(rawfile,'rt',encoding='utf8') as f:raw=json.load(f)
     check=metrics(raw)
     if any(not np.isclose(check[k],r['metrics'][k]) for k in KEYS):raise ValueError('Resume metrics mismatch')
     print('SKIP VERIFIED '+stem,flush=True)
    else:call(alg,path,rep)
    completed+=1;print('PROGRESS %d/630'%completed,flush=True)
 if any(sha(x)!=h for x,h in hashes.items()) or any(sha(ROOT/x)!=h for x,h in code.items()):raise ValueError('Input/model/config/code changed during batch')
 tables=summarize(out,paths)
 write(out/'summary.json',dict(status='completed',runs=630,plan=plan,tables=tables,inputs_and_models_unchanged=True))
 archive=out.with_name(out.name+'_feedback.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for x in sorted(out.iterdir()):z.write(x,x.name)
 print('EXPERIMENT PASS: 630 runs. Feedback: '+str(archive.resolve()),flush=True)

if __name__=='__main__':main()
