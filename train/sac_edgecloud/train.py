from support import *
import argparse,random,time,copy

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--config',default='train/config.json')
    p.add_argument('--datasets',nargs='+',default=['eua_dataset','google_cluster_trace','alibaba_cluster_trace'])
    p.add_argument('--task-counts',nargs='+',type=int,default=[500,1000,2000])
    p.add_argument('--scenarios',nargs='+',choices=pp.SCENARIOS,default=pp.SCENARIOS)
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--validate-every',type=int,default=20)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',default='train/outputs_sac')
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--replay-capacity',type=int,default=5000)
    p.add_argument('--updates-per-episode',type=int,default=100)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if min(args.episodes,args.validate_every,args.batch_size,args.updates_per_episode,*args.task_counts)<1 or args.replay_capacity<args.batch_size:
        p.error('Invalid counts or replay smaller than batch')
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    torch.set_num_threads(1)
    cfg=runtime_config(args.config,args.seed)
    sizes=sorted(set(args.task_counts));prepared=[]
    for dataset in args.datasets:
        train,val=pp.prepare(args.manifest,dataset,sizes)
        coverage=len(sizes)*len(args.scenarios)*max(sum(len(t)==n for _,t,_ in train) for n in sizes)
        if not args.preflight and args.episodes<coverage:
            p.error('Episodes must be >= %d to visit every train instance/scenario'%coverage)
        prepared.append((dataset,train,val))
        print(dataset,'train=',len(train),'validation=',len(val),'coverage_cycle=',coverage,flush=True)
    if args.preflight:
        print('PREFLIGHT PASS. No training or test-set loading performed.');return
    signature=code_hashes()
    for dataset,tr,va in prepared:
        folder=Path(args.out)/('seed_%d'%args.seed)/dataset/'sac'
        contract=dict(environment_signature=cfg.signature(),dataset=dataset,sizes=sizes,scenarios=args.scenarios,
            batch_size=args.batch_size,capacity=args.replay_capacity,updates_per_episode=args.updates_per_episode,
            seed=args.seed,device=args.device,validate_every=args.validate_every,train=pp.sources(tr),validation=pp.sources(va),code=signature)
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
        learner=Learner(cfg,args.device,args.replay_capacity)
        best=float('inf');best_ep=None;seen=set();start=1
        if args.resume:
            if not (folder/'resume.pt').exists():raise FileNotFoundError(folder/'resume.pt')
            # Only load trusted resume files created locally by this script.
            state=torch.load(folder/'resume.pt',map_location=args.device,weights_only=False)
            if state['contract']!=contract:raise ValueError('Resume contract changed; use a new output folder')
            learner.load_state_dict(state['learner']);pp.restore_rng(state['rng'])
            best,best_ep,seen,start=state['best'],state['best_episode'],set(state['seen']),state['episode']+1
            if start>args.episodes:raise ValueError('Training already reached requested episodes')
            with (folder/'history.jsonl').open(encoding='utf8') as f:logs=[json.loads(l) for l in f if l.strip()]
            (folder/'history.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in logs if v['episode']<start),encoding='utf8')
        else:
            if folder.exists() and any(folder.iterdir()):raise FileExistsError('Output exists; use --resume or new --out: '+str(folder))
            folder.mkdir(parents=True,exist_ok=True)
        pp.write(folder/'config.json',dict(environment=cfg.dict(),arguments=vars(args),contract=contract))
        pp.write(folder/'summary.json',dict(status='running',dataset=dataset))
        for ep in range(start,args.episodes+1):
            (source,tasks,meta),scenario=pp.choose_episode(ep,tr,sizes,args.scenarios)
            policy=Policy(cfg,learner.actor,args.seed+ep,args.device,explore=True,dataset=dataset)
            t0=time.perf_counter();env=pp.Monitor(tasks,cfg,pp.scenario(tasks,cfg,scenario));result=env.run(policy)
            pp.score(result,cfg);rows,reward_trace=transitions(policy,result)
            learner.replay.extend(rows);rollout_time=time.perf_counter()-t0
            before=[x.detach().clone() for x in learner.actor.parameters()]
            t0=time.perf_counter();losses=[]
            for _ in range(args.updates_per_episode):
                v=learner.update(args.batch_size)
                if v is not None:losses.append(v)
            update_time=time.perf_counter()-t0
            delta=sum(float((a.detach()-b).square().sum()) for a,b in zip(learner.actor.parameters(),before))**.5
            seen.add((str(source),scenario))
            log=dict(episode=ep,instance=str(source),scenario=scenario,task_count=len(tasks),
                reward_mean=float(np.mean([v['reward'] for v in reward_trace])),
                rt_improvement_rate=float(np.mean([v['response_improved'] for v in reward_trace])),
                qv_improvement_rate=float(np.mean([v['queue_improved'] for v in reward_trace])),
                theta_mean=float(np.mean([v['theta'] for v in reward_trace])),
                updates=learner.updates,actor_delta_l2=delta,rollout_seconds=rollout_time,
                update_seconds=update_time,last_loss=losses[-1] if losses else None)
            if ep%args.validate_every==0 or ep==args.episodes:
                ev=evaluate(cfg,va,args.scenarios,args.seed+10000,dataset,actor=learner.actor,device=args.device)
                log['validation_score']=ev['score']
                if ev['score']<best:
                    best,best_ep=ev['score'],ep
                    save_policy(learner,cfg,dataset,folder/'sac.pt',dict(best_episode=ep,validation_score=best,contract=contract))
                    pp.write(folder/'best_validation.json',ev)
            with (folder/'history.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(log)+'\n')
            state=dict(contract=contract,learner=learner.state_dict(),rng=pp.rng_state(),best=best,best_episode=best_ep,seen=sorted(seen),episode=ep)
            tmp=folder/'resume.tmp';torch.save(state,tmp);tmp.replace(folder/'resume.pt')
            print('%s | sac | episode %d/%d | N=%d | %s | updates=%d | actor_delta=%.6g | best=%s'%(dataset,ep,args.episodes,len(tasks),scenario,learner.updates,delta,best_ep),flush=True)
        if learner.updates==0:raise RuntimeError('No optimizer updates; batch too large')
        if len(seen)!=len(tr)*len(args.scenarios):raise RuntimeError('Incomplete training exposure')
        pp.write(folder/'summary.json',dict(status='completed',dataset=dataset,episodes=args.episodes,updates=learner.updates,
            best_episode=best_ep,validation_score=best,checkpoint_sha256=pp.sha(folder/'sac.pt'),
            environment_signature=cfg.signature(),code=signature,coverage=len(seen),
            original_paper_results_reproduced=False,convergence_claimed=False))

if __name__=='__main__':main()
