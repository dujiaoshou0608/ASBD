"""Run from the project root with python experiments/run_exp2.py. Frozen-policy six-stage benchmark; independent source windows and paired control."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse, bisect, csv, gzip, hashlib, importlib, json, math, os
from pathlib import Path
import random, subprocess, sys, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALGS = ['fcfs','pso','psnet','gat_madrl','fdedge','sac','asbd']
DATASETS = ['eua_dataset', 'google_cluster_trace']
NAMES = ['normal_pre', 'pressure_50_up', 'pressure_70', 'pressure_85', 'pressure_50_down', 'normal_recovery']
FRACTIONS = [0., .5, .7, .85, .5, 0.]
EXPECTED = {
'eua_dataset': ['86d44a75aa502b4a26fb33e0290e6bb4af14ee79559ed77687438e7a884fdfa0','9eaebc1ac2131f9ac7ac32cc03af5679e11891b4137b45f5466fc5b664d652e8','6b5df7d58c1c7aab8bf66e6ae17bb300e86fbb0c03b40c77dc4ccd215fab8e32'],
'google_cluster_trace': ['5c0f509545ba6948bbc81617b72737277c6135fe0eb72f3005f02e4008d8890b','a68c62079fb3b2a38ad2c3415dfcfee76306f03bde0114da1df5b83d81bbee8e','8f95ba0511d3b5334de70358f19171eb0513ece61929f2097b2d94ef90ed9b3c']}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');q.replace(p)
def csvwrite(p, rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ec(): return ROOT/'benchmark/edge_cloud'
def model(alg,ds):
    if alg == 'asbd': alg = 'qatd3_moss'
    return ec()/'algorithms'/alg/'model'/ds/('psnet.ckpt' if alg=='psnet' else alg+'.pt')
def boot():
    sys.path.insert(0,str(ec()));sys.path.insert(0,str(ROOT/'train/common'))
    import torch
    torch.set_num_threads(1)
    from simenv import Config,Environment
    from simenv.instances import load_instance,select_instances
    return torch,Config,Environment,load_instance,select_instances

def schedule(T):
    edges=[0.]+[float(math.floor(T*f)) for f in (.15,.30,.45,.60,.75)]+[float(T)]
    if any(b<=a for a,b in zip(edges,edges[1:])): raise ValueError('Arrival span too short')
    return edges

def monitor_class(Environment):
    class SixStageMonitor(Environment):
        # Same non-preemptive reservation semantics as pressure_probe.Monitor.
        # Boundaries lie on the existing 1-unit control grid; no engine change.
        def __init__(self,tasks,cfg,dynamic):
            if cfg.service_model!='fixed_duration' or cfg.control_interval!=1.:
                raise ValueError('Requires original fixed_duration, control_interval=1')
            self.T=float(tasks[:,4].max());self.edges=schedule(self.T)
            self.dynamic=dynamic;self.history=[]
            self.background=np.zeros_like(cfg.capacities,dtype=float)
            super().__init__(tasks,cfg)
        def requested_fraction(self):
            if not self.dynamic or self.time>=self.T:return 0.
            return FRACTIONS[bisect.bisect_right(self.edges,self.time)-1]
        def _process(self):
            self.usage-=self.background;self.background[:]=0
            super()._process()
            for sid in (0,1):
                self.background[sid,0]=min(self.requested_fraction()*self.cap[sid,0],max(0.,self.cap[sid,0]-self.usage[sid,0]))
            self.usage+=self.background
            if np.any(self.usage>self.cap+1e-8):raise AssertionError('CPU capacity exceeded')
        def _sample(self):
            super()._sample()
            row=dict(time=float(self.time),backlog=sum(r['status'] in ('waiting','cloud_queue') for r in self.records),
                     requested_fraction=self.requested_fraction(),
                     realized_fraction=float(np.mean(self.background[:2,0]/self.cap[:2,0])))
            # Right-continuous state AFTER any same-time dispatch. No artificial
            # zero-duration arrival spikes in either peaks or means.
            if self.history and self.history[-1]['time']==self.time:self.history[-1]=row
            else:self.history.append(row)
    return SixStageMonitor

def interval(history,left,right,key='backlog'):
    if not history or history[0]['time']>left or history[-1]['time']<right or right<=left:
        raise ValueError('History does not cover requested interval')
    area=0.;peak=0.
    for h,nxt in zip(history,history[1:]):
        dt=min(right,nxt['time'])-max(left,h['time'])
        if dt>0:area+=dt*h[key];peak=max(peak,h[key])
    return area/(right-left),peak

def recovery(history,release,T,reference=None):
    """First sustained <=1 task (or <=normal+1), confirmation time minus release.
    No extrapolation past last arrival. None means right-censored, never zero.
    """
    hold=max(1.,.05*T)
    times=sorted({release,T}|{h['time'] for h in history if release<h['time']<T}|
                 ({h['time'] for h in reference if release<h['time']<T} if reference else set()))
    def values(rows):return [h['time'] for h in rows]
    ht=values(history);rt=values(reference) if reference else []
    beginning=None;onset=confirmation=None
    for left,right in zip(times,times[1:]):
        q=history[bisect.bisect_right(ht,left)-1]['backlog']
        limit=1+(reference[bisect.bisect_right(rt,left)-1]['backlog'] if reference else 0)
        if q<=limit:
            if beginning is None:beginning=left
            if right-beginning>=hold-1e-9:
                onset=beginning-release;confirmation=beginning+hold-release;break
        else:beginning=None
    return dict(recovery_time=confirmation,recovery_onset=onset,recovered=confirmation is not None,
                censored=confirmation is None,hold_duration=hold,observation_limit=T-release,
                criterion='backlog <= paired normal backlog + 1' if reference else 'backlog <= 1',
                time_definition='confirmation time minus final pressure release')

def load_policy(alg,ds,cfg,seed):
    p=model(alg,ds)
    if alg=='fcfs':
        from algorithms.fcfs.main import make_policy
        return make_policy(cfg)
    if alg=='pso':
        from algorithms.pso.online_adapter import PSOPermutationPolicy
        return PSOPermutationPolicy(cfg,seed=seed)
    if alg=='psnet':
        if read(p.with_suffix(p.suffix+'.pressure.json'))['sha256']!=sha(p):
            raise ValueError('PSNET pressure checkpoint mismatch')
        from algorithms.psnet.online_adapter import TrainedPSNETPolicy
        return TrainedPSNETPolicy(cfg,p,seed=seed)
    if alg=='fdedge' and sha(ec()/'algorithms/fdedge/agent.py')!='3cac76b07fc09828e921eb6c3ef75834c5d423fd35373adcd546e4d23f50d852':
        raise ValueError('FDEdge requires the previously verified feasible-argmax fix')
    if alg=='asbd':
        sys.path.insert(0,str(ROOT/'train/qatd3_moss_edgecloud'))
        rt=importlib.import_module('runtime');f=read(p.with_name('freeze.json'))
        if (f['checkpoint_sha256']!=sha(p) or f['dataset']!=ds or
            f['environment_code']!=rt.environment_hashes() or f['runtime_code']!=rt.signature() or
            f['contract']['train_code']!=rt.code_hashes()):
            raise ValueError('QAT freeze mismatch. Do NOT regenerate freeze to bypass it.')
        return rt.QATD3MOSSPolicy(cfg,checkpoint=p,dataset=ds)
    if alg=='gat_madrl':
        side=read(p.with_suffix('.pt.pressure.json'))
        if side['sha256']!=sha(p):raise ValueError('GAT pressure import record mismatch')
        from algorithms.gat_madrl.cloud_agent import load_policy as load_gat
        return load_gat(cfg,p,dataset=ds,device='cpu')
    return importlib.import_module('algorithms.'+alg+'.agent').make_policy(cfg,checkpoint=p,dataset=ds,seed=seed,device='cpu')

def cfg_check(cfg):
    expected=dict(capacities=[[1.]*4 for _ in range(5)],speeds=[1.]*5,cloud_enabled=True,
        cloud_slots=2,cloud_speed=1.,network_delay=100.,service_model='fixed_duration',control_interval=1.,horizon=None)
    if any(cfg.dict()[k]!=v for k,v in expected.items()):raise ValueError('Config differs from original experiment 2: '+str(expected))

def get_inputs(manifest,select):
    from benchmark.edge_cloud.data import DataGenerator
    m=(ROOT/manifest).resolve();d=read(m)
    if d.get('status')!='ok' or d.get('protocol')!='exp2_sixstage_v2':
        raise ValueError('Use manifest generated by prepare_exp2.py')
    chosen=[];seen={ds:set() for ds in DATASETS}
    for f in d['files']:
        path=(m.parent/f['path']).resolve()
        if m.parent not in path.parents or sha(path)!=f['file_sha256']:raise ValueError('Input path/checksum mismatch')
        t,meta=DataGenerator.load_instance(path,expected_task_n=2000)
        ds=f['dataset'];ids=set(meta['source_ids'])
        if ds not in DATASETS or meta['split']!='test' or meta['dataset']!=ds or len(ids)!=2000 or ids & seen[ds]:
            raise ValueError('Wrong split or overlapping source tasks')
        seen[ds].update(ids)
        edges=schedule(float(t[:,4].max()))
        if abs(float(t[:,4].min()))>1e-9:raise ValueError('Arrival origin must be zero')
        arrivals=[int(np.sum((t[:,4]>=a)&(t[:,4]<b))) for a,b in zip(edges,edges[1:])]
        chosen.append(dict(dataset=ds,instance=path.stem,path=str(path),T=float(t[:,4].max()),
            edges=edges,phase_arrivals=arrivals,file_sha256=sha(path)))
    for ds in DATASETS:
        if sum(x['dataset']==ds for x in chosen)!=d['instances_per_dataset']:raise ValueError('Incomplete manifest')
    return m,chosen

def files_for_plan(config,manifest,inputs):
    files=[Path(__file__).resolve(),config,manifest]+[Path(x['path']) for x in inputs]
    dirs=[ec()/'algorithms/fcfs',ec()/'simenv',ec()/'experiment1',ROOT/'train/common',ROOT/'train/qatd3_moss_edgecloud']
    for alg in ALGS:
        dirs.append(ec()/'algorithms'/('qatd3_moss' if alg == 'asbd' else alg))
        for ds in DATASETS:
            if alg in ('fcfs','pso'):continue
            p=model(alg,ds);files.append(p)
            if alg=='asbd':files.append(p.with_name('freeze.json'))
            if alg in ('gat_madrl','psnet'):files.append(p.with_suffix(p.suffix+'.pressure.json'))
    for d in dirs:files.extend(d.rglob('*.py'))
    files += [ec()/'data.py', ROOT/'experiments/backlog_metrics.py']
    return {str(p):sha(p) for p in sorted({Path(x).resolve() for x in files},key=str)}

def assert_hashes(plan):
    for p,h in plan['hashes'].items():
        if sha(p)!=h:raise ValueError('Frozen batch input/code/model changed: '+p)

def worker(args):
    from experiments.backlog_metrics import queue_intervals,interval_stats,zeros
    torch,Config,Environment,load_instance,_=boot()
    plan=read(args.worker);job=plan['jobs'][args.job]
    random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(job['seed'])
    cfg=Config.load(plan['config'],seed=job['seed']);cfg_check(cfg)
    policy=load_policy(job['algorithm'],job['dataset'],cfg,job['seed'])
    if args.check_only:
        print('MODEL PASS',job['algorithm'],job['dataset'],flush=True);return
    assert_hashes(plan)
    tasks,meta=load_instance(job['path'])
    if meta['dataset']!=job['dataset']:raise ValueError('Dataset mismatch')
    env=monitor_class(Environment)(tasks,cfg,job['scenario']=='dynamic')
    with torch.no_grad():result=env.run(policy)
    # Retain failed simulations for diagnosis, never count them as successful.
    diagnostic=Path(plan['out'])/'diagnostics'/(job['id']+'.json.gz')
    diagnostic.parent.mkdir(exist_ok=True)
    with gzip.open(diagnostic,'wt',encoding='utf8') as f:json.dump(dict(result,history=env.history,job=job),f,allow_nan=False)
    m=result['metrics']
    if len(result['tasks'])!=2000 or any(r['status']!='completed' for r in result['tasks']) or any(m[k] for k in ('unfinished','infeasible','rejected_actions')):
        raise RuntimeError('Incomplete/infeasible/rejected rollout; retained batch is not valid')
    # Independent integral identity catches broken logging (including cloud queue).
    mean,_=interval(env.history,0.,env.history[-1]['time'])
    if not np.isclose(mean*env.history[-1]['time']/2000,m['avg_queue_wait'],rtol=1e-6,atol=1e-7):
        raise AssertionError('Queue integral disagrees with task waiting times')
    if not all(any(abs(h['time']-t)<1e-8 for h in env.history) for t in job['edges']):
        raise AssertionError('A pressure boundary was skipped')
    ints=queue_intervals(result['tasks']);C=max(float(r['finish']) for r in result['tasks'])
    if not np.isclose(sum(b-a for a,b in ints)/2000,m['avg_queue_wait'],rtol=1e-6,atol=1e-7):
        raise ValueError('Task-level queue reconstruction mismatch')
    first,stable=zeros(ints,job['T'],C)
    tail=dict(first_zero=first,sustained_zero=stable,all_completed=C,
        first_zero_delay=first-job['T'],sustained_zero_delay=stable-job['T'],completion_delay=C-job['T'],
        tail_backlog_area=interval_stats(ints,job['T'],C)['area'])
    # 60 normalized windows, split at exact rounded pressure boundaries.
    bounds=sorted(set(np.linspace(0,job['T'],61).tolist()+job['edges']))
    windows=[dict(start=a,end=b,start_normalized=a/job['T'],end_normalized=b/job['T'],
        backlog_time_mean=interval_stats(ints,a,b)['mean']) for a,b in zip(bounds,bounds[1:])]
    stages=[]
    for i,(left,right) in enumerate(zip(job['edges'],job['edges'][1:])):
        avg,peak=interval(env.history,left,right)
        exact=interval_stats(ints,left,right)
        if not np.isclose(avg,exact['mean']):raise ValueError('Stage history/task integral mismatch')
        avg,peak=exact['mean'],exact['peak']
        realized,_=interval(env.history,left,right,'realized_fraction')
        stages.append(dict(stage=NAMES[i],start=left,end=right,requested_fraction=FRACTIONS[i] if job['scenario']=='dynamic' else 0.,
                           realized_fraction_mean=realized,backlog_time_mean=avg,backlog_peak=peak,arrivals=job['phase_arrivals'][i]))
    result.update(job=job,history=env.history,stages=stages,recovery=recovery(env.history,job['edges'][5],job['T']),
                  checkpoint_sha256=sha(model(job['algorithm'],job['dataset'])) if job['algorithm'] not in ('fcfs','pso') else None,
                  tail=tail,windows=windows,benchmark_version=2)
    assert_hashes(plan)
    out=Path(plan['out'])/'raw'/(job['id']+'.json.gz');temp=out.with_suffix('.tmp')
    with gzip.open(temp,'wt',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False)
    temp.replace(out)
    write(out.with_suffix('.receipt.json'),dict(job=job,sha256=sha(out)))
    diagnostic.unlink()
    print('RUN PASS',job['id'],flush=True)

def load_raw(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)

def valid_result(plan,job):
    p=Path(plan['out'])/'raw'/(job['id']+'.json.gz');receipt=p.with_suffix('.receipt.json')
    if not p.exists() or not receipt.exists():return False
    r=read(receipt)
    if r['job']!=job or r['sha256']!=sha(p):raise ValueError('Resume checksum/job mismatch: '+job['id'])
    return True

def summarize(plan):
    from collections import defaultdict
    out=Path(plan['out']);stages=[];tails=[];wins=[];quality=[];phase_by_job={}
    # Stream raw results: do not hold 1440 trajectories in RAM.
    for j in plan['jobs']:
        if not valid_result(plan,j):raise ValueError('Missing valid result '+j['id'])
        r=load_raw(out/'raw'/(j['id']+'.json.gz'))
        base={k:j[k] for k in ('dataset','algorithm','instance','scenario','repeat','seed')}
        stages.extend(dict(**base,**v) for v in r['stages'])
        tails.append(dict(**base,**r['tail']))
        wins.extend(dict(**base,**v) for v in r['windows'])
        quality.append(dict(**base,**{k:r['metrics'][k] for k in ('completed','unfinished','infeasible','rejected_actions','cloud_ratio','avg_queue_wait')}))
        phase_by_job[(j['dataset'],j['instance'],j['repeat'],j['scenario'],j['algorithm'])]=r['stages']
    for name,rows in [('stage_metrics',stages),('tail_metrics',tails),('windows',wins),('quality_checks',quality)]:csvwrite(out/(name+'.csv'),rows)
    grouped=defaultdict(list)
    for r in stages:grouped[tuple(r[k] for k in ('dataset','algorithm','scenario','stage','instance'))].append(r['backlog_time_mean'])
    per=[dict(zip(('dataset','algorithm','scenario','stage','instance'),key),backlog_time_mean=float(np.mean(v)),repeats=len(v)) for key,v in grouped.items()]
    csvwrite(out/'stage_per_instance.csv',per)
    groups=defaultdict(list)
    for r in per:groups[tuple(r[k] for k in ('dataset','algorithm','scenario','stage'))].append(r)
    summary=[]
    for key,rr in groups.items():
        v=np.array([r['backlog_time_mean'] for r in sorted(rr,key=lambda x:x['instance'])]);n=len(v)
        # Circular moving-block bootstrap over chronological instances. Blocks
        # of ceil(sqrt(n)) retain short-range temporal dependence; intervals
        # are exploratory when source blocks remain dependent.
        rng=np.random.default_rng(2026);L=max(1,int(np.ceil(np.sqrt(n))))
        starts=rng.integers(0,n,size=(2000,int(np.ceil(n/L))))
        idx=((starts[:,:,None]+np.arange(L))%n).reshape(2000,-1)[:,:n]
        ci=np.percentile(v[idx].mean(axis=1),[2.5,97.5]) if n>1 else [None,None]
        summary.append(dict(zip(('dataset','algorithm','scenario','stage'),key),n_instances=n,
            mean=float(v.mean()),sd=float(v.std(ddof=1)) if n>1 else None,
            ci95_low=None if n==1 else float(ci[0]),ci95_high=None if n==1 else float(ci[1]),bootstrap_block_instances=L))
    csvwrite(out/'stage_summary.csv',summary)
    paired=[]
    for key,ss in phase_by_job.items():
        ds,inst,rep,mode,alg=key
        if mode!='dynamic' or alg!='asbd':continue
        normal=phase_by_job[(ds,inst,rep,'normal',alg)]
        for a,b in zip(ss,normal):paired.append(dict(dataset=ds,instance=inst,repeat=rep,stage=a['stage'],
            stress_mean=a['backlog_time_mean'],normal_mean=b['backlog_time_mean'],
            stress_minus_normal=a['backlog_time_mean']-b['backlog_time_mean']))
    csvwrite(out/'asbd_paired_stage_delta.csv',paired)
    comparisons=[]
    lookup={(r['dataset'],r['algorithm'],r['scenario'],r['stage'],r['instance']):r['backlog_time_mean'] for r in per}
    for ds in DATASETS:
        instances=sorted({r['instance'] for r in per if r['dataset']==ds})
        for stage in NAMES:
            for alg in ALGS[:-1]:
                delta=np.array([lookup[ds,'asbd','dynamic',stage,i]-lookup[ds,alg,'dynamic',stage,i] for i in instances])
                comparisons.append(dict(dataset=ds,stage=stage,baseline=alg,n_instances=len(delta),
                    qat_minus_baseline_mean=float(delta.mean()),wins=int(np.sum(delta < -1e-9)),ties=int(np.sum(abs(delta)<=1e-9)),losses=int(np.sum(delta>1e-9))))
    csvwrite(out/'paired_algorithm_comparison.csv',comparisons)
    assert_hashes(plan)
    write(out/'completion_report.json',dict(status='passed',expected_runs=len(plan['jobs']),completed_runs=len(plan['jobs']),
        pressure='non-preemptive background CPU reservation; requested fraction may differ from realized fraction',
        backlog='waiting + cloud_queue; excludes transit/running',observation='six main stages [0,T); separate full drain after T',
        statistics='Mean over repeats within instance, then over instances. Circular moving-block bootstrap 2000 draws; no claim that repeats or adjacent windows are independent.',
        time_unit='simulation units; not assumed milliseconds'))
    # Share compact tables/receipts; retain potentially huge raw trajectories locally.
    archive=out/'exp2_sixstage_v2_feedback.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*')):
            if p.is_file() and p.suffix in ('.csv','.json'):z.write(p,p.name)
        for p in sorted((out/'raw').glob('*.receipt.json')):z.write(p,p.relative_to(out))
    print('COMPLETE %d/%d. Feedback: %s'%(len(plan['jobs']),len(plan['jobs']),archive),flush=True)

def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=str(ROOT));p.add_argument('--config',default='train/config.json')
    p.add_argument('--manifest',default='datasets/exp2/manifest.json')
    p.add_argument('--out',default='results/exp2')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--preflight',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true');p.add_argument('--summarize-only',action='store_true')
    p.add_argument('--worker');p.add_argument('--job',type=int);p.add_argument('--check-only',action='store_true')
    a=p.parse_args();ROOT=Path(a.root).resolve()
    if a.worker:return worker(a)
    if a.repeats<1:raise ValueError('repeats must be positive')
    _,Config,_,_,select=boot();config=(ROOT/a.config).resolve();cfg=Config.load(config);cfg_check(cfg)
    if cfg.observation_delay or cfg.observation_noise or cfg.observation_missing:raise ValueError('Requires exact telemetry')
    manifest,inputs=get_inputs(a.manifest,select);out=(ROOT/a.out).resolve();jobs=[]
    for inp in inputs:
        for rep in range(a.repeats):
            seed=int(np.random.SeedSequence([2026,DATASETS.index(inp['dataset']),int(inp['instance'][-3:]),rep]).generate_state(1)[0])
            for alg in ALGS:
                for mode in (['normal','dynamic'] if alg=='asbd' else ['dynamic']):
                    j=dict(inp,algorithm=alg,scenario=mode,repeat=rep,seed=seed)
                    j['id']='__'.join((inp['dataset'],inp['instance'],alg,mode,'rep%d'%rep));jobs.append(j)
    plan=dict(version=2,root=str(ROOT),config=str(config),manifest=str(manifest),out=str(out),jobs=jobs,
        hashes=files_for_plan(config,manifest,inputs),pressure_servers=[0,1],fractions=FRACTIONS,repeats=a.repeats)
    planfile=out/'plan.json'
    if out.exists() and any(out.iterdir()):
        if not planfile.exists() or read(planfile)!=plan:raise ValueError('Existing plan differs; use a new output directory. No overwrite.')
        if any((out/'raw').glob('*.json.gz')) and not (a.resume or a.preflight or a.summarize_only):raise ValueError('Results exist; use --resume')
    out.mkdir(parents=True,exist_ok=True);(out/'raw').mkdir(exist_ok=True);write(planfile,plan)
    def call(i,check=False):
        cmd=[sys.executable,str(Path(__file__).resolve()),'--root',str(ROOT),'--worker',str(planfile),'--job',str(i)]
        if check:cmd.append('--check-only')
        subprocess.run(cmd,check=True,cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    try:
        if a.summarize_only:return summarize(plan)
        checked=set()
        for i,j in enumerate(jobs):
            key=(j['dataset'],j['algorithm'])
            if key not in checked:call(i,True);checked.add(key)
        write(out/'preflight.json',dict(status='passed',policy_dataset_pairs=len(checked),instances=len(inputs),runs=len(jobs)))
        print('PREFLIGHT PASS: %d policy/dataset pairs, %d instances, %d runs.'%(len(checked),len(inputs),len(jobs)),flush=True)
        if a.preflight:return
        selected=set()
        for i,j in enumerate(jobs):
            key=(j['dataset'],j['algorithm'],j['scenario'])
            if a.smoke and key in selected:continue
            selected.add(key)
            if a.resume and valid_result(plan,j):print('SKIP',j['id'],flush=True);continue
            print('RUN %d/%d %s'%(i+1,len(jobs),j['id']),flush=True);call(i)
        if a.smoke:
            print('SMOKE PASS: 16 full simulations, retained for resume.',flush=True);return
        (out/'failure.json').unlink(missing_ok=True);summarize(plan)
    except Exception as e:
        write(out/'failure.json',dict(status='failed',error_type=type(e).__name__,error=str(e)));raise
if __name__=='__main__':main()
