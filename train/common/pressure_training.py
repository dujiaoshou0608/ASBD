"""Matched pressure exposure for PSNET and GAT-MADRL; Python 3.9+."""
from __future__ import annotations
import argparse,copy,csv,json,random,shutil,sys,time
from collections import Counter
from datetime import datetime
from pathlib import Path
from pressure_protocol import *
from pressure_backends import make_backend

def parser(algorithm):
    p=argparse.ArgumentParser(description=algorithm+' matched MOSS pressure training')
    p.add_argument('--manifest',required=True)
    p.add_argument('--datasets',nargs='+',default=['eua_dataset','google_cluster_trace','alibaba_cluster_trace'])
    p.add_argument('--task-counts',nargs='+',type=int,default=[500,1000,2000])
    p.add_argument('--config',default=str(ROOT/'train/config.json'))
    p.add_argument('--out',default=str(ROOT/'train/outputs_simple'))
    p.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=SCENARIOS)
    p.add_argument('--episodes',type=int,default=100);p.add_argument('--validate-every',type=int,default=20)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--updates-per-episode',type=int,default=16)
    p.add_argument('--replay-capacity',type=int,default=10000)
    p.add_argument('--preflight',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--backup-existing',action='store_true',help='Archive only this algorithm output before fresh training')
    return p

def validate_args(p,a):
    if min(a.episodes,a.validate_every,a.batch_size,a.updates_per_episode,a.replay_capacity,*a.task_counts)<1:p.error('Counts must be positive')
    if a.seed<0 or a.seed>2**32-10001:p.error('Seed out of range')
    if a.replay_capacity<a.batch_size:p.error('Replay capacity must be >= batch size')
    if a.resume and a.backup_existing:p.error('Choose resume OR backup-existing')
    if len(set(a.datasets))!=len(a.datasets) or len(set(a.scenarios))!=len(a.scenarios):p.error('Duplicate selections')
    if any(not d or d in ('.','..') or '/' in d or '\\' in d for d in a.datasets):p.error('Dataset must be a simple name')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')

def dependency_check(cfg):
    if len(cfg.capacities)!=5 or cfg.horizon is not None:raise ValueError('Requires five edge servers and unlimited horizon')
    if cfg.control_interval!=1:raise ValueError('MOSS pressure protocol requires control_interval=1')
    if cfg.service_model!='fixed_duration':raise ValueError('This MOSS Monitor reserves capacity; cpu_share slowdown is not implemented. Use the same fixed_duration config as MOSS.')
    if cfg.observation_delay or cfg.observation_noise or cfg.observation_missing:
        raise ValueError('This strict no-rejected-actions protocol expects exact observations, as in the supplied MOSS setup')

def contract_for(a,algorithm,cfg,ds,tr,va):
    return dict(version=VERSION,algorithm=algorithm,dataset=ds,environment=cfg.dict(),
        sizes=sorted(set(a.task_counts)),scenarios=a.scenarios,seed=a.seed,device=a.device,
        runtime=dict(python=sys.version.split()[0],numpy=np.__version__,torch=str(torch.__version__)),
        validate_every=a.validate_every,batch_size=a.batch_size,updates_per_episode=a.updates_per_episode,
        replay_capacity=a.replay_capacity,manifest_sha256=sha(a.manifest),train=sources(tr),validation=sources(va),
        code=code_signature(algorithm),selection='balanced mean over size/scenario: (avg_response + avg_queue_wait + .25*p95_response)/time_scale',
        training_objective='PSNET dual costs avg_response/makespan; GAT original cloud-v2 dense response+makespan reward',
        pressure='MOSS Monitor; first two servers; 70% CPU or RAM background; middle third of arrival span; nonpreemptive',
        notion_source='https://www.notion.so/41347840cfdd8084969bf13b752f2046')

def smoke(algorithm,cfg,a):
    # A true onset and release, including multi-task queues; no real/test tasks used.
    tasks=np.array([[.6,.1,.1,.6,float(i//4*4),5.+i%3] for i in range(16)],float)
    with isolated_rng():
        torch.manual_seed(a.seed);backend=make_backend(algorithm,cfg,'preflight_synthetic',a)
        checks=[]
        for sc in a.scenarios:
            policy=backend.policy(a.seed);env=Monitor(tasks,cfg,scenario(tasks,cfg,sc));result=env.run(policy)
            score(result,cfg);e=exposure(env)
            if sc!='normal' and not e['injected']:raise AssertionError('Synthetic pressure did not activate')
            if sc!='normal':
                p=env.pressure
                if not any(h['time']>=p['end'] and not np.asarray(h['background']).any() for h in env.history):
                    raise AssertionError('Pressure did not release')
            checks.append(dict(scenario=sc,completed=result['metrics']['completed'],pressure=e))
        return checks

def save_history(out,history):
    if not history:return
    temp=out/'history.csv.tmp'
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    temp.replace(out/'history.csv')

def run(a,algorithm,cfg,ds,tr,va):
    sizes=sorted(set(a.task_counts));contract=contract_for(a,algorithm,cfg,ds,tr,va)
    out=Path(a.out)/('seed_%d'%a.seed)/ds/algorithm
    if not a.resume and out.exists():
        if not a.backup_existing:raise FileExistsError(str(out)+' exists; use --backup-existing for fresh pressure training')
        backup=Path(a.out)/'_before_pressure'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/('seed_%d'%a.seed)/ds/algorithm
        backup.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(out),str(backup));print('BACKUP '+str(backup),flush=True)
    if a.resume and not (out/'resume.pt').is_file():raise FileNotFoundError('No pressure resume.pt: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    backend=make_backend(algorithm,cfg,ds,a);path=out/backend.filename
    best=None;best_ep=None;selected=None;start=0;history=[];coverage=set();counts=Counter();learning_episodes=0
    if a.resume:
        # Only this run's trusted resume.pt: it contains numpy replay/RNG objects.
        saved=torch.load(out/'resume.pt',map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Resume code/data/config/runtime/device changed, or old static checkpoint. Start fresh using --backup-existing.')
        backend.load_state_dict(saved['backend']);restore_rng(saved['rng'])
        start=saved['episode'];best=saved['best'];best_ep=saved['best_episode'];selected=saved['selected']
        history=saved['history'];coverage=set(saved['coverage']);counts=Counter(saved['counts']);learning_episodes=saved['learning_episodes']
        if a.episodes<start:raise ValueError('--episodes below completed episode')
        if selected is not None:torch.save(selected,out/'selected.tmp');(out/'selected.tmp').replace(path)
        save_history(out,history)
        # Remove only reports beyond the durable resume commit, not training data/models.
        for report in out.glob('validation_*.json'):
            if int(report.stem.split('_')[-1])>start:report.unlink()
    write(out/'config.json',contract)
    # An old successful summary must not masquerade as completion of an extended run.
    if (out/'summary.json').exists(): (out/'summary.json').replace(out/'summary_previous.json')
    def checkpoint(ep):
        state=dict(contract=contract,episode=ep,backend=backend.state_dict(),rng=rng_state(),
                   best=best,best_episode=best_ep,selected=selected,history=history,coverage=sorted(coverage),
                   counts=dict(counts),learning_episodes=learning_episodes)
        torch.save(state,out/'resume.tmp');(out/'resume.tmp').replace(out/'resume.pt')
        save_history(out,history)
    if start==0:checkpoint(0)
    small=small_validation(va,sizes)
    for ep in range(start+1,a.episodes+1):
        (source,tasks,_),sc=choose_episode(ep,tr,sizes,a.scenarios)
        print('%s | %s | episode %d/%d | N=%d | scenario=%s'%(ds,algorithm,ep,a.episodes,len(tasks),sc),flush=True)
        begin=time.perf_counter();policy=backend.policy(a.seed+ep,explore=True,episode=ep)
        env=Monitor(tasks,cfg,scenario(tasks,cfg,sc));result=env.run(policy);train_score=score(result,cfg)
        rollout=time.perf_counter()-begin;begin=time.perf_counter()
        stats=backend.update(policy,result,a);update_seconds=time.perf_counter()-begin
        pressure=exposure(env);coverage.add(str(source));counts[str(len(tasks))+'/'+sc]+=1
        learning_episodes+=int(stats['actor_learning_signal'])
        validation=None
        if ep%a.validate_every==0 or ep==a.episodes:
            if algorithm=='gat_madrl' and not backend.learner.updates:raise RuntimeError('No GAT gradient updates; reduce batch-size for smoke tests')
            validation=evaluate(backend,cfg,small,a.scenarios,a.seed+10000)
            if best is None or validation['score']<best:
                best=validation['score'];best_ep=ep
                backend.save(out/'selected.tmp',dict(episode=ep,seed=a.seed,task_counts=sizes,training_scenarios=a.scenarios,
                             validation_score=best,training_protocol=VERSION,contract=contract))
                selected=torch.load(out/'selected.tmp',map_location='cpu',weights_only=True)
                (out/'selected.tmp').replace(path)
            write(out/('validation_%04d.json'%ep),validation)
        history.append(dict(episode=ep,task_n=len(tasks),scenario=sc,source=str(source),selection_score=train_score,
                      rollout_seconds=rollout,update_seconds=update_seconds,
                      validation_score=validation['score'] if validation else '',
                      pressure_injected=pressure['injected'],max_realized_fraction=pressure['max_realized_fraction'],
                      pressure_request=json.dumps(pressure['requested']),
                      background_area=json.dumps(pressure['realized_background_area']),stats=json.dumps(stats)))
        checkpoint(ep)
        print('  saved; rollout=%.2fs update=%.2fs best_episode=%s actor_signal=%s'%(rollout,update_seconds,best_ep,stats['actor_learning_signal']),flush=True)
    if selected is None:raise RuntimeError('No selected model')
    full=evaluate(backend,cfg,va,a.scenarios,a.seed+10000,path)
    wanted={str(p) for p,_,_ in small};groups={}
    for r in full['instances']:
        if r['instance'] in wanted:groups.setdefault((r['task_n'],r['scenario']),[]).append(r['score'])
    replay=float(np.mean([np.mean(v) for v in groups.values()]))
    if not np.isclose(replay,best,rtol=1e-6,atol=1e-7):raise RuntimeError('Reloaded validation score mismatch')
    expected={str(n)+'/'+sc for n in sizes for sc in a.scenarios}
    warnings=[]
    if learning_episodes==0:warnings.append('No actor learning signal in any episode; completion is not effective policy learning.')
    if not expected.issubset(counts):warnings.append('Episode budget did not cover all size/scenario combinations.')
    injected={sc:sum(bool(r['pressure_injected']) for r in history if r['scenario']==sc) for sc in a.scenarios}
    for sc in a.scenarios:
        if sc!='normal' and not injected[sc]:warnings.append('No realized background pressure in '+sc)
    summary=dict(status='completed',algorithm=algorithm,dataset=ds,protocol=VERSION,completed_episodes=a.episodes,
        best_episode=best_ep,best_validation_score=best,checkpoint=str(path),checkpoint_sha256=sha(path),
        checkpoint_replay_pass=True,full_validation=full,train_instances_seen=len(coverage),train_instances_total=len(tr),
        size_scenario_episodes=dict(counts),pressure_injected_episodes=injected,actor_learning_episodes=learning_episodes,
        warnings=warnings,all_size_scenario_pairs_seen=expected.issubset(counts),
        convergence_claimed=False,original_paper_reproduction=False,formal_entry_bound=False,
        caveat='Shared-cloud adaptation. Matching exposure/selection is not matching architecture, optimization budget, or proving superiority.')
    write(out/'summary.json',summary)
    print('TRAIN COMPLETE '+str(path),flush=True)
    for w in warnings:print('WARNING: '+w,flush=True)
    return summary

def main(algorithm):
    p=parser(algorithm);a=p.parse_args();validate_args(p,a);torch.set_num_threads(1)
    cfg=Config.load(a.config,seed=a.seed);dependency_check(cfg)
    sizes=sorted(set(a.task_counts));prepared=[(ds,*prepare(a.manifest,ds,sizes)) for ds in a.datasets]
    checks=smoke(algorithm,cfg,a)
    for ds,tr,va in prepared:
        planned=Counter(str(len(choose_episode(ep,tr,sizes,a.scenarios)[0][1]))+'/'+choose_episode(ep,tr,sizes,a.scenarios)[1] for ep in range(1,a.episodes+1))
        print(ds+' plan '+json.dumps(dict(planned)),flush=True)
        out=Path(a.out)/('seed_%d'%a.seed)/ds/algorithm
        if out.exists() and not a.resume and not a.backup_existing:
            print('Existing output will be protected; use --backup-existing for a new training run.',flush=True)
    if a.preflight:
        print('PREFLIGHT PASS: correct algorithm, train/validation provenance, all requested synthetic pressure scenarios; no test files read.',flush=True)
        return
    for ds,tr,va in prepared:run(a,algorithm,cfg,ds,tr,va)

if __name__=='__main__':raise SystemExit('Use train/psnet_edgecloud/train.py or train/gat_madrl_edgecloud/train.py')
