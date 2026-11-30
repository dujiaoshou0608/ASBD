from __future__ import annotations
import argparse,random
from collections import deque
from runtime import *
from data_checks import prepare

def main():
    p=argparse.ArgumentParser(description='Independent ASBD prototype trainer')
    p.add_argument('--manifest',default=str(ROOT/'datasets/standard/manifest.json'))
    p.add_argument('--config',default=str(ROOT/'train/config.json'))
    p.add_argument('--datasets',nargs='+',choices=['alibaba_cluster_trace','eua_dataset','google_cluster_trace'],default=['alibaba_cluster_trace'])
    p.add_argument('--task-counts',nargs='+',type=int,default=[500,1000,2000])
    p.add_argument('--scenarios',nargs='+',choices=['normal','cpu','memory'],default=['normal','cpu','memory'])
    p.add_argument('--episodes',type=int,default=100);p.add_argument('--validate-every',type=int,default=20)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--out',default=str(ROOT/'train/outputs_asbd'))
    p.add_argument('--batch-size',type=int,default=128);p.add_argument('--replay-size',type=int,default=50000)
    p.add_argument('--updates-per-episode',type=int,default=100);p.add_argument('--warmup-episodes',type=int,default=9)
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--gamma',type=float,default=1.)
    p.add_argument('--exploration-noise',type=float,default=.2);p.add_argument('--balance-weight',type=float,default=.02)
    p.add_argument('--count-slack',type=int,default=2);p.add_argument('--delay-slack',type=float,default=.05)
    p.add_argument('--no-balance-guard',action='store_true');p.add_argument('--no-queue-features',action='store_true')
    p.add_argument('--preflight',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.episodes,a.validate_every,a.batch_size,a.replay_size,a.updates_per_episode,*a.task_counts)<1:p.error('positive counts required')
    if a.replay_size<a.batch_size or a.warmup_episodes<0 or a.balance_weight<0 or a.exploration_noise<0 or not 0<a.gamma<=1 or a.lr<=0:p.error('invalid training parameters')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    torch.set_num_threads(1);cfg=Config.load(a.config,seed=a.seed)
    if len(cfg.capacities)!=5 or cfg.horizon is not None or cfg.control_interval!=1:raise ValueError('requires 5 servers, unlimited horizon, control interval 1')
    opt=Options(count_slack=a.count_slack,delay_slack=a.delay_slack,balance_guard=not a.no_balance_guard,queue_features=not a.no_queue_features)
    prepared=prepare(a.manifest,a.datasets,sorted(set(a.task_counts)))
    for ds,tr,va in prepared:
        if a.preflight:
            torch.manual_seed(a.seed);agent=TD3(state_dim(cfg));reports={}
            # All requested sizes x scenarios, one validation instance each; no test data.
            for n in sorted(set(a.task_counts)):
                row=next(r for r in va if len(r[1])==n)
                for sc in a.scenarios:
                    print('PREFLIGHT %s N=%d %s'%(ds,n,sc),flush=True)
                    r,t=rollout(row[1],cfg,ds,sc,agent,opt,balance_weight=a.balance_weight)
                    for _ in range(2):loss=agent.update(t[:min(32,len(t))])
                    reports[str(n)+'/'+sc]=dict(result=r,update=loss)
            write(Path(a.out)/'preflight'/(ds+'.json'),dict(status='passed',reports=reports,performance_superiority_established=False))
            print('PREFLIGHT PASS '+ds,flush=True)
        else:run(a,cfg,ds,tr,va,opt)

def run(a,cfg,ds,tr,va,opt):
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);sampler=random.Random(a.seed)
    agent=TD3(state_dim(cfg),a.device,a.lr);replay=deque(maxlen=a.replay_size)
    out=Path(a.out)/('seed_'+str(a.seed))/ds/'asbd'
    if out.exists() and not a.resume:raise FileExistsError(str(out)+' exists; use --resume or a fresh --out')
    out.mkdir(parents=True,exist_ok=True)
    contract=dict(args={k:v for k,v in vars(a).items() if k not in ('episodes','out','resume','preflight')},options=opt.dict(),environment=cfg.dict(),environment_code=environment_hashes(),train_code=code_hashes(),runtime_code=signature(),train=source_rows(tr),validation=source_rows(va),
        reward='negative response+queue integrals/time_scale, plus telescoping N*balance_weight*edge_count_variance/(N/5); rewards sum to -N*objective',
        selection='equal-weight mean across size/scenario groups of (response+queue+.25*p95)/time_scale + balance_weight*count_variance/(N/5)')
    path=out/'asbd.pt';resume=out/'resume.pt';best=None;best_ep=None;start=0
    if a.resume:
        state=torch.load(resume,map_location='cpu',weights_only=False) # trusted locally generated resume only
        if state['contract']!=contract:raise ValueError('resume contract mismatch')
        agent.restore(state['agent']);replay.extend(state['replay']);rng.bit_generator.state=state['numpy_rng'];sampler.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
        start=state['episode'];best=state['best'];best_ep=state['best_episode']
        if state['selected'] is not None:save(path,state['selected'])
        for f in out.glob('episode_*.json'):
            if int(f.stem.split('_')[1])>start:f.unlink()
        for f in (out/'checkpoints').glob('episode_*.pt'):
            if int(f.stem.split('_')[1])>start:f.unlink()
    if a.episodes<start:raise ValueError('episodes below resumed episode')
    write(out/'contract.json',contract)
    def snap(ep):
        save(resume,dict(contract=contract,agent=agent.state(),replay=list(replay),numpy_rng=rng.bit_generator.state,python_rng=sampler.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             episode=ep,best=best,best_episode=best_ep,selected=torch.load(path,map_location='cpu',weights_only=True) if best is not None else None))
    if not start:snap(0)
    sizes=sorted(set(a.task_counts));groups={n:[r for r in tr if len(r[1])==n] for n in sizes}
    for ep in range(start+1,a.episodes+1):
        n=sizes[(ep-1)%len(sizes)];mode=a.scenarios[((ep-1)//len(sizes))%len(a.scenarios)]
        row=groups[n][((ep-1)//(len(sizes)*len(a.scenarios)))%len(groups[n])]
        print('%s episode %d/%d N=%d scenario=%s'%(ds,ep,a.episodes,n,mode),flush=True)
        record,trans=rollout(row[1],cfg,ds,mode,actor_cpu(agent),opt,noise=a.exploration_noise,rng=rng,random_action=ep<=a.warmup_episodes,balance_weight=a.balance_weight,gamma=a.gamma)
        replay.extend(trans);loss=None
        if len(replay)>=a.batch_size:
            pop=list(replay)
            for _ in range(a.updates_per_episode):loss=agent.update(sampler.sample(pop,a.batch_size))
        validation=None
        if (ep%a.validate_every==0 or ep==a.episodes) and agent.updates:
            print('  validation: all requested scales/scenarios/instances',flush=True)
            validation=evaluate(va,cfg,ds,actor_cpu(agent),opt,a.scenarios,a.balance_weight)
            candidate=export(agent,cfg,ds,opt,dict(episode=ep,score=validation['score'],contract=contract))
            save(out/'checkpoints'/('episode_%04d.pt'%ep),candidate)
            if best is None or validation['score']<best:best=validation['score'];best_ep=ep;save(path,candidate)
        write(out/('episode_%04d.json'%ep),dict(train=record,losses=loss,updates=agent.updates,validation=validation))
        snap(ep)
        print('  avg_response=%.6f count_var=%.3f updates=%d best_episode=%s'%(record['metrics']['avg_response'],record['metrics']['task_count_variance'],agent.updates,best_ep),flush=True)
    if best is None:raise RuntimeError('no trained validation checkpoint; insufficient replay')
    selected=torch.load(path,map_location='cpu',weights_only=True);agent.actor.load_state_dict(selected['actor'])
    final=evaluate(va,cfg,ds,actor_cpu(agent),opt,a.scenarios,a.balance_weight)
    if not np.isclose(final['score'],best,rtol=1e-6,atol=1e-7):raise AssertionError('selected checkpoint replay mismatch')
    write(out/'summary.json',dict(status='completed',best_episode=best_ep,validation=final,checkpoint_sha256=digest(path),frozen=False,performance_superiority_established=False))
    print('TRAIN COMPLETE '+str(path),flush=True)
if __name__=='__main__':main()
