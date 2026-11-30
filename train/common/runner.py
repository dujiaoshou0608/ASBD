from base import *
from trainers import initialize,update_ps,update_gat
import argparse,time,csv,random

def evaluate_current(algorithm,model,cfg,dataset,rows,seed):
    groups={};results=[]
    was_training=getattr(model,'training',None)
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        for k,(source,tasks,meta) in enumerate(rows,1):
            torch.manual_seed(seed)
            if algorithm=='psnet':policy=OnlinePSNET(cfg,ps_state(model,cfg,dataset,{}),seed)
            else:
                policy=model;policy.training=False;policy.trace=[]
            started=time.perf_counter()
            with torch.no_grad():r=Environment(tasks,cfg).run(policy)
            cost=valid_result(r);groups.setdefault(len(tasks),[]).append(cost)
            results.append(dict(instance=str(source),task_n=len(tasks),cost=cost))
            print('  validation %d/%d N=%d cost=%.6f seconds=%.1f'%(k,len(rows),len(tasks),cost,time.perf_counter()-started),flush=True)
    if was_training is not None:model.training=was_training
    return dict(score=float(np.mean([np.mean(v) for v in groups.values()])),instances=results)

def main(algorithm):
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',default=['eua_dataset','google_cluster_trace','alibaba_cluster_trace'])
    p.add_argument('--task-counts',type=int,nargs='+',required=True,help='Exactly the task sizes planned for experiment 1')
    p.add_argument('--manifest',default=str(ROOT/'benchmark/edge_cloud/instances_step2/manifest.json'))
    p.add_argument('--config',default=str(ROOT/'train/config.json'))
    p.add_argument('--out',default=str(ROOT/'train/outputs_simple'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--validate-every',type=int,default=20)
    p.add_argument('--preflight',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.episodes,a.validate_every,*a.task_counts)<1:p.error('Counts must be positive')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    torch.set_num_threads(1)
    cfg=Config.load(a.config,seed=a.seed)
    if len(cfg.capacities)!=5 or cfg.horizon is not None:p.error('Requires five edge servers and unlimited horizon')
    prepared=[]
    for dataset in a.datasets:
        train,val=splits(a.manifest,dataset)
        sizes=sorted(set(a.task_counts))
        train=[r for r in train if len(r[1]) in sizes];val=[r for r in val if len(r[1]) in sizes]
        for n in sizes:
            nt=sum(len(r[1])==n for r in train);nv=sum(len(r[1])==n for r in val)
            if not nt or not nv:raise ValueError('%s N=%d missing train/validation'%(dataset,n))
            print('%s N=%d train=%d validation=%d'%(dataset,n,nt,nv),flush=True)
        small=[]
        for n in sizes:small+=sorted([r for r in val if len(r[1])==n],key=lambda r:str(r[0]))[:2]
        prepared.append((dataset,train,val,small,sizes))
    if a.preflight:return
    for dataset,train,val,small,sizes in prepared:
        run(a,algorithm,cfg,dataset,train,val,small,sizes)

def run(a,algorithm,cfg,dataset,train,val,small,sizes):
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    model,nets,opts,sched=initialize(algorithm,cfg,a.device)
    out=Path(a.out)/('seed_'+str(a.seed))/dataset/algorithm
    if out.exists() and not a.resume:raise FileExistsError(str(out)+' exists; use --resume or another --out')
    out.mkdir(parents=True,exist_ok=True)
    groups={n:[i for i,r in enumerate(train) if len(r[1])==n] for n in sizes}
    rng=random.Random(a.seed)
    for g in groups.values():rng.shuffle(g)
    contract=dict(version=1,algorithm=algorithm,dataset=dataset,environment=cfg.dict(),sizes=sizes,seed=a.seed,device=a.device,validate_every=a.validate_every,train=sources(train),validation=sources(val),code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    best=float('inf');best_ep=None;start=0;coverage=set()
    path=out/(algorithm+('.ckpt' if algorithm=='psnet' else '.pt'))
    if a.resume and (out/'resume.pt').exists():
        s=torch.load(out/'resume.pt',map_location=a.device,weights_only=True)
        if s['contract']!=contract:raise ValueError('Resume requires identical code/data/config/device/validation interval. Old task_sweep checkpoints are not compatible.')
        for n,v in zip(nets,s['nets']):n.load_state_dict(v)
        for o,v in zip(opts,s['opts']):o.load_state_dict(v)
        for sc,v in zip(sched,s['sched']):sc.load_state_dict(v)
        torch.set_rng_state(s['rng'].cpu())
        if s['cuda_rng'] is not None:torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda_rng']])
        start=s['episode'];best=s['best'];best_ep=s['best_ep'];coverage=set(s['coverage'])
        if start and best_ep is not None and not path.exists():raise FileNotFoundError(path)
    elif a.resume and any(out.iterdir()):raise RuntimeError('Output exists without a resumable checkpoint')
    write(out/'config.json',contract)
    def checkpoint(ep):
        state=dict(contract=contract,episode=ep,best=best,best_ep=best_ep,coverage=sorted(coverage),nets=[n.state_dict() for n in nets],opts=[o.state_dict() for o in opts],sched=[s.state_dict() for s in sched],rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        tmp=out/'resume.tmp';torch.save(state,tmp);tmp.replace(out/'resume.pt')
    if start==0:checkpoint(0)
    hist=out/'history.csv'
    for ep in range(start+1,a.episodes+1):
        n=sizes[(ep-1)%len(sizes)];g=groups[n];idx=g[((ep-1)//len(sizes))%len(g)]
        source,tasks,_=train[idx];beg=time.perf_counter()
        print('%s %s episode %d/%d N=%d started'%(dataset,algorithm,ep,a.episodes,n),flush=True)
        if algorithm=='psnet':r,stats=update_ps(model,nets,opts,sched,cfg,tasks,dataset,a.seed+ep,a.device)
        else:r,stats=update_gat(model,nets,opts,cfg,tasks,a.device)
        elapsed=time.perf_counter()-beg;coverage.add(str(source));score='';vt=0.
        print('  train seconds=%.1f cost=%.6f'%(elapsed,valid_result(r)),flush=True)
        if ep%a.validate_every==0 or ep==a.episodes:
            beg=time.perf_counter();v=evaluate_current(algorithm,model,cfg,dataset,small,a.seed+10000);vt=time.perf_counter()-beg;score=v['score']
            if score<best:
                best=score;best_ep=ep
                save_model(algorithm,model,cfg,dataset,path,dict(episode=ep,protocol='common-online',seed=a.seed))
        checkpoint(ep)
        fresh=not hist.exists()
        with hist.open('a',newline='',encoding='utf8') as f:
            w=csv.writer(f)
            if fresh:w.writerow(['episode','task_n','cost','train_seconds','validation_cost','validation_seconds','losses'])
            w.writerow([ep,n,valid_result(r),elapsed,score,vt,json.dumps(stats['losses'])])
    if best_ep is None:raise RuntimeError('No selected model; increase episodes')
    # Final evaluation of exactly one selected checkpoint. Does not reselect.
    full=evaluate(algorithm,cfg,path,val,[a.seed+10000])
    # Verify saved checkpoint yields the same small-validation score.
    wanted={str(r[0]) for r in small};by_size={}
    for row in full['instances']:
        if row['instance'] in wanted:by_size.setdefault(row['task_n'],[]).append(row['cost'])
    replay_score=float(np.mean([np.mean(v) for v in by_size.values()]))
    if not np.isclose(replay_score,best,rtol=1e-5,atol=1e-6):raise RuntimeError('Checkpoint validation replay mismatch')
    write(out/'summary.json',dict(status='completed',algorithm=algorithm,dataset=dataset,completed_episodes=max(start,a.episodes),best_episode=best_ep,best_small_validation_cost=best,full_validation=full,train_instances_seen=len(coverage),train_instances_total=len(train),checkpoint=str(path),protocol='common-online adapted training; not original private-simulator training',formal_entry_bound=False))
    print('Saved '+str(path),flush=True)
