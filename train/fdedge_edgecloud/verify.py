from pathlib import Path
import sys,tempfile,collections,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'benchmark/edge_cloud'));sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
import torch
from simenv import Config,Environment
from algorithms.fdedge.agent import build,Policy,transitions,update,save,make_policy
from train import evaluate,pp

def main():
    torch.set_num_threads(1);torch.manual_seed(9)
    cfg=Config(network_delay=2,time_scale=10)
    rng=np.random.default_rng(1);tasks=np.column_stack([rng.uniform(.1,.7,(30,4)),np.arange(30)//3,rng.uniform(1,4,30)])
    model=build(cfg);policy=Policy(cfg,model,seed=3);result=Environment(tasks,cfg).run(policy)
    pp.score(result,cfg);replay=collections.deque(transitions(policy,result));before=[x.detach().clone() for x in model.actor.parameters()]
    loss=update(model,replay,8)
    delta=sum(float((a.detach()-b).square().sum()) for a,b in zip(model.actor.parameters(),before))
    assert loss['actor_gradient']>0 and delta>0
    s=torch.zeros(1,34);h=torch.zeros(1,6)
    torch.manual_seed(1);x=model.actor(s,h)
    torch.manual_seed(1);y=model.actor(s,h+1)
    assert not torch.equal(x,y),'Feedback ignored'
    for sc in pp.SCENARIOS:
        e=pp.Monitor(tasks,cfg,pp.scenario(tasks,cfg,sc));p=Policy(cfg,model,3);r=e.run(p);pp.score(r,cfg)
        if sc!='normal':assert pp.exposure(e)['injected']
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'fdedge.pt';save(model,cfg,'synthetic',f,{})
        torch.manual_seed(11);r1=Environment(tasks,cfg).run(Policy(cfg,model,3))
        p=make_policy(cfg,f,'synthetic',3)
        torch.manual_seed(11);r2=Environment(tasks,cfg).run(p)
        assert [r['target'] for r in r1['tasks']]==[r['target'] for r in r2['tasks']]
        try:make_policy(cfg,f,'wrong',3)
        except ValueError:pass
        else:raise AssertionError('Dataset guard absent')
    report=dict(status='passed',actor_gradient=loss['actor_gradient'],actor_delta_squared=delta,
        history_feedback_effective=True,normal_cpu_memory_complete=True,checkpoint_roundtrip=True,dataset_guard=True,
        original_paper_results_reproduced=False,formal_dataset_training_completed=False)
    Path('fdedge_verify.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
