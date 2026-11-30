from pathlib import Path
import sys,argparse,json,random,collections,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmark/edge_cloud'))
sys.path.insert(0,str(ROOT/'train/common'))
import numpy as np
import torch
import pressure_protocol as pp
from algorithms.fdedge.agent import build,Policy,transitions,update,save,make_policy

def evaluate(cfg,model,rows,scenarios,seed,path=None,dataset=None,device='cpu'):
    groups={};details=[]
    with pp.isolated_rng(),torch.no_grad():
        for source,tasks,meta in rows:
            for sc in scenarios:
                torch.manual_seed(seed)
                policy=make_policy(cfg,path,dataset,seed,device=device) if path else Policy(cfg,model,seed)
                torch.manual_seed(seed) # Model construction must not shift diffusion noise.
                env=pp.Monitor(tasks,cfg,pp.scenario(tasks,cfg,sc));r=env.run(policy);v=pp.score(r,cfg)
                groups.setdefault((len(tasks),sc),[]).append(v)
                details.append(dict(instance=str(source),scenario=sc,score=v,metrics=r['metrics'],pressure=pp.exposure(env)))
                print('  validation N=%d %s score=%.6f'%(len(tasks),sc,v),flush=True)
    return dict(score=float(np.mean([np.mean(v) for v in groups.values()])),instances=details)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True);p.add_argument('--config',default='train/config.json')
    p.add_argument('--datasets',nargs='+',default=['eua_dataset','google_cluster_trace','alibaba_cluster_trace'])
    p.add_argument('--task-counts',nargs='+',type=int,default=[500,1000,2000])
    p.add_argument('--scenarios',nargs='+',choices=pp.SCENARIOS,default=pp.SCENARIOS)
    p.add_argument('--episodes',type=int,default=100);p.add_argument('--validate-every',type=int,default=20)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--out',default='train/outputs_fdedge');p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--updates-per-episode',type=int,default=100);p.add_argument('--replay-capacity',type=int,default=50000)
    p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if min(a.episodes,a.validate_every,a.batch_size,a.updates_per_episode,*a.task_counts)<1:p.error('Positive counts required')
    if a.replay_capacity<a.batch_size:p.error('replay-capacity must be >= batch-size')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    torch.set_num_threads(1);cfg=pp.Config.load(a.config,seed=a.seed)
    if len(cfg.capacities)!=5 or cfg.horizon is not None:raise ValueError('Requires five edge servers and unlimited horizon')
    if cfg.observation_delay or cfg.observation_noise or cfg.observation_missing:raise ValueError('v1 requires exact current telemetry')
    prepared=[]
    for ds in a.datasets:
        tr,va=pp.prepare(a.manifest,ds,sorted(set(a.task_counts)));prepared.append((ds,tr,va))
        print(ds,'train=',len(tr),'validation=',len(va),flush=True)
    if a.preflight:
        print('PREFLIGHT PASS: data/config only; run verify.py for algorithm checks.');return
    for ds,tr,va in prepared:
        torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
        model=build(cfg,a.device);replay=collections.deque(maxlen=a.replay_capacity);memories={};seen=set()
        out=Path(a.out)/('seed_'+str(a.seed))/ds/'fdedge'
        out.mkdir(parents=True,exist_ok=False)
        path=out/'fdedge.pt';best=float('inf');best_ep=None;updates=0
        contract=dict(algorithm='fdedge',dataset=ds,config=cfg.dict(),arguments=vars(a),train=pp.sources(tr),validation=pp.sources(va),
                      common_sha256={x.name:pp.sha(x) for x in (ROOT/'train/common').glob('*.py')},
                      adaptation='feedback diffusion + discrete SAC in common cloud-edge environment; no original-paper performance claim')
        pp.write(out/'config.json',contract)
        small=pp.small_validation(va,sorted(set(a.task_counts)))
        for ep in range(1,a.episodes+1):
            (source,tasks,meta),sc=pp.choose_episode(ep,tr,sorted(set(a.task_counts)),a.scenarios)
            memory=memories.setdefault((str(source),sc),{})
            policy=Policy(cfg,model,a.seed+ep,memory,ds)
            env=pp.Monitor(tasks,cfg,pp.scenario(tasks,cfg,sc));result=env.run(policy);cost=pp.score(result,cfg)
            replay.extend(transitions(policy,result));last=None
            for _ in range(a.updates_per_episode):
                stat=update(model,replay,a.batch_size)
                if stat is not None:last=stat;updates+=1
            seen.add(str(source));score=None
            if ep%a.validate_every==0 or ep==a.episodes:
                if not updates:raise RuntimeError('No updates; reduce batch size or increase workload')
                v=evaluate(cfg,model,small,a.scenarios,a.seed+10000);score=v['score']
                if score<best:
                    best=score;best_ep=ep
                    save(model,cfg,ds,path,dict(episode=ep,validation_score=best,updates=updates))
            with (out/'history.jsonl').open('a',encoding='utf8') as f:
                f.write(json.dumps(dict(episode=ep,size=len(tasks),scenario=sc,score=cost,validation_score=score,update=last,updates=updates))+'\n')
            print('%s fdedge episode %d/%d N=%d scenario=%s updates=%d best=%s'%(ds,ep,a.episodes,len(tasks),sc,updates,best_ep),flush=True)
        # Reload selected CPU model, reproduce small selection score before full validation.
        replayed=evaluate(cfg,None,small,a.scenarios,a.seed+10000,path,ds,device=a.device)
        if not np.isclose(replayed['score'],best,rtol=1e-4,atol=1e-6):raise RuntimeError('Checkpoint replay mismatch; model not approved for export')
        full=evaluate(cfg,None,va,a.scenarios,a.seed+10000,path,ds,device=a.device)
        pp.write(out/'summary.json',dict(status='completed',dataset=ds,best_episode=best_ep,updates=updates,
            train_instances_seen=len(seen),train_instances_total=len(tr),validation=full,
            checkpoint_sha256=pp.sha(path),checkpoint=str(path),original_paper_results_reproduced=False))
        print('Saved',path,flush=True)
if __name__=='__main__':main()
