from support import *
import argparse

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--config',default='train/config.json')
    p.add_argument('--dataset',required=True)
    p.add_argument('--task-count',type=int,default=3000)
    p.add_argument('--scenarios',nargs='+',choices=pp.SCENARIOS,default=['normal'])
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    if Path(args.out).exists():p.error('Choose new --out; existing results are preserved')
    torch.set_num_threads(1);cfg=runtime_config(args.config,args.seed)
    rows=pp.select_instances(args.manifest,'test',[args.dataset],task_n=args.task_count)
    if not rows:p.error('No matching test instances')
    checkpoint=ROOT/'benchmark/edge_cloud/algorithms/sac/model'/args.dataset/'sac.pt'
    v=evaluate(cfg,rows,args.scenarios,args.seed+10000,args.dataset,path=checkpoint,full=True)
    v.update(environment=cfg.dict(),environment_signature=cfg.signature(),checkpoint_sha256=pp.sha(checkpoint),
        algorithm='sac',evaluation_seed=args.seed+10000,
        timing_protocol=dict(unit='ms',within_run_std_ddof=0,across_instances_std_ddof=1,device='cpu',threads=1))
    pp.write(args.out,v);print('Saved',args.out)

if __name__=='__main__':main()
