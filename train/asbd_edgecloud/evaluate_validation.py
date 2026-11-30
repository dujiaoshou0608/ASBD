"""Controlled validation ablations; never defaults to test split."""
import argparse
from runtime import *
from simenv.instances import select_instances

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True)
    p.add_argument('--task-counts',nargs='+',type=int,default=[500,1000,2000]);p.add_argument('--scenarios',nargs='+',default=['normal','cpu','memory'],choices=['normal','cpu','memory'])
    a=p.parse_args();torch.set_num_threads(1)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cfg=Config.load(a.config,seed=c['metadata']['contract']['environment']['seed'])
    ASBDPolicy(cfg,checkpoint=a.checkpoint,dataset=c['dataset'])
    rows=[r for r in select_instances(a.manifest,'validation',[c['dataset']]) if len(r[1]) in a.task_counts]
    if not rows:raise ValueError('no validation instances')
    agent=TD3(state_dim(cfg));agent.actor.load_state_dict(c['actor']);opt=Options(**c['options']);bw=c['metadata']['contract']['args']['balance_weight']
    result={}
    for name,fixed,guard in [('learned',False,opt.balance_guard),('fixed_score',True,opt.balance_guard),('learned_no_guard_inference_ablation',False,False)]:
        variant=Options(**{**opt.dict(),'balance_guard':guard})
        print(name,flush=True);result[name]=evaluate(rows,cfg,c['dataset'],agent,variant,a.scenarios,bw,fixed)
    write(a.out,dict(checkpoint_sha256=digest(a.checkpoint),results=result,warning='inference-only no-guard ablation is not independently retrained; no statistical superiority claimed'))
if __name__=='__main__':main()
