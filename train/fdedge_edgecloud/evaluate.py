from train import *
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--config',default='train/config.json');p.add_argument('--dataset',required=True);p.add_argument('--task-count',type=int,default=3000);p.add_argument('--seed',type=int,default=2026);p.add_argument('--out',default='fdedge_test.json');p.add_argument('--scenarios',nargs='+',choices=pp.SCENARIOS,default=['normal']);a=p.parse_args()
torch.set_num_threads(1);cfg=pp.Config.load(a.config,seed=a.seed)
rows=pp.select_instances(a.manifest,'test',[a.dataset],task_n=a.task_count)
path=ROOT/'benchmark/edge_cloud/algorithms/fdedge/model'/a.dataset/'fdedge.pt'
v=evaluate(cfg,None,rows,a.scenarios,a.seed+10000,path,a.dataset);pp.write(a.out,v);print('Saved',a.out)
