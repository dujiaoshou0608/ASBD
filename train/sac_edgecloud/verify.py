from support import *
from algorithms.sac.agent import reward_components,distribution
import argparse,tempfile,copy,random

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='train/sac_check/report.json');args=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7);random.seed(7)
    cfg=pp.Config(network_delay=2,time_scale=10)
    assert reward_components(2,1,1,2,.2)==(.8,1.,0.)
    assert reward_components(1,2,2,1,.8)==(.8,0.,1.)
    assert reward_components(1,1,1,1,.5)==(0.,0.,0.)
    learner=Learner(cfg,capacity=5000)
    rng=np.random.default_rng(7)
    tasks=np.column_stack([rng.uniform(.05,.3,(36,4)),np.arange(36)//3,np.full(36,3.)])
    actor_before=copy.deepcopy(learner.actor.state_dict());reward_diagnostics=[]
    for scenario in pp.SCENARIOS:
        env=pp.Monitor(tasks,cfg,pp.scenario(tasks,cfg,scenario))
        policy=Policy(cfg,learner.actor,7,explore=True)
        result=env.run(policy);pp.score(result,cfg)
        if scenario!='normal':assert pp.exposure(env)['injected']
        rows,rewards=transitions(policy,result);learner.replay.extend(rows)
        assert len(rows)==len(tasks) and rows[-1][-1]==1 and all(r[-1]==0 for r in rows[:-1])
        assert all(0<=r['reward']<=1 for r in rewards)
        assert all(row['mask'][row['action']]==1 for row in policy.trace)
        reward_diagnostics += rewards
    qbefore=[copy.deepcopy(n.state_dict()) for n in (learner.q1,learner.q2)]
    t_before=[x.detach().clone() for x in learner.t1.parameters()]
    loss=learner.update(16)
    assert loss['actor_gradient_l1']>0
    assert any(not torch.equal(v,actor_before[k]) for k,v in learner.actor.state_dict().items())
    for net,before in zip((learner.q1,learner.q2),qbefore):assert any(not torch.equal(v,before[k]) for k,v in net.state_dict().items())
    for old,source,target in zip(t_before,learner.q1.parameters(),learner.t1.parameters()):
        assert torch.allclose(target,old*(1-learner.tau)+source*learner.tau,atol=1e-7)
    mask=torch.tensor([[1,0,0,0,0,0]],dtype=torch.float32)
    prob,lp=distribution(learner.actor,torch.zeros(1,learner.dim),mask)
    assert prob[0,0]==1 and torch.all(prob[0,1:]==0) and torch.isfinite(lp).all()
    # Saved learner + RNG reproduces the next update, not just inference.
    state=copy.deepcopy(learner.state_dict());rng_state=pp.rng_state()
    learner.update(16);expected=copy.deepcopy(learner.state_dict())
    clone=Learner(cfg);clone.load_state_dict(state);pp.restore_rng(rng_state);clone.update(16)
    for a,b in zip(expected['nets'],clone.state_dict()['nets']):
        for key in a:assert torch.equal(a[key],b[key])
    assert torch.equal(expected['log_alpha'],clone.log_alpha.detach().cpu())
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'sac.pt';save_policy(learner,cfg,'synthetic',path,{})
        a=pp.Monitor(tasks,cfg,None).run(Policy(cfg,learner.actor,9))
        b=pp.Monitor(tasks,cfg,None).run(make_policy(cfg,path,'synthetic',9))
        assert [t['target'] for t in a['tasks']]==[t['target'] for t in b['tasks']]
        for dataset,config in [('wrong',cfg),('synthetic',pp.Config(network_delay=3,time_scale=10))]:
            try:make_policy(config,path,dataset)
            except ValueError:pass
            else:raise AssertionError('Missing checkpoint guard')
    # Policy only sees an observation; appended future tasks cannot alter first action.
    first=pp.Monitor(tasks,cfg,None).observe()
    second=pp.Monitor(np.vstack([tasks,[.1,.1,.1,.1,1000,5]]),cfg,None).observe()
    assert Policy(cfg,learner.actor,1).decide(first)==Policy(cfg,learner.actor,1).decide(second)
    # Verify no learning during inference.
    saved=copy.deepcopy(learner.actor.state_dict())
    pp.Monitor(tasks,cfg,None).run(Policy(cfg,learner.actor,9))
    assert all(torch.equal(v,saved[k]) for k,v in learner.actor.state_dict().items())
    report=dict(status='passed',reward_equations_17_19=True,actor_and_both_critics_update=True,
        masked_actions=True,soft_update=True,terminal_bootstrap_mask=True,checkpoint_roundtrip=True,
        dataset_environment_guards=True,next_update_resume_exact=True,normal_cpu_memory_complete=True,
        future_tasks_invisible=True,inference_does_not_learn=True,
        reward_response_signal=any(r['response_improved'] for r in reward_diagnostics),
        reward_queue_signal=any(r['queue_improved'] for r in reward_diagnostics),
        original_paper_results_reproduced=False,finite_job_adaptation=True,convergence_claimed=False)
    assert report['reward_response_signal'] and report['reward_queue_signal']
    pp.write(args.out,report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
