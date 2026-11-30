"""Meaningful synthetic checks; this is not a performance benchmark."""
from __future__ import annotations
import argparse,copy,tempfile
from runtime import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'train/outputs_asbd/verification.json'));a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(2026);cfg=Config();agent=TD3(state_dim(cfg));opt=Options()
    tasks=np.array([[.28,.1,.05,.35,i//3,6+i%8] for i in range(60)],float);reports={};all_t=[]
    for mode in ('normal','cpu','memory'):
        r,t=rollout(tasks,cfg,'alibaba_cluster_trace',mode,agent,opt,full=True)
        assert r['metrics']['completed']==len(tasks)
        if mode!='normal':assert np.sum(r['pressure']['realized_background_area'])>0
        all_t+=t;reports[mode]=dict(metrics=r['metrics'],reward_sum=r['reward_sum'])
    before=copy.deepcopy(agent.actor.state_dict());target=copy.deepcopy(agent.at.state_dict())
    first=agent.update(all_t[:32]);assert all(torch.equal(before[k],agent.actor.state_dict()[k]) for k in before)
    second=agent.update(all_t[:32]);assert any(not torch.equal(before[k],agent.actor.state_dict()[k]) for k in before)
    assert second['actor_grad_norm']>0 and any(not torch.equal(target[k],agent.at.state_dict()[k]) for k in target)
    # All continuous controls are bounded; actual decoder responds to action changes.
    obs=Environment(tasks,cfg).observe();obs['pending']=obs['pending'][:1]
    pa=ASBDPolicy(cfg,agent=agent);pa.on_tick(obs);state,_,_=pa.context(obs)
    assert agent.choose(state).shape==(4,) and np.max(np.abs(agent.choose(state)))<=1
    class Constant:
        def __init__(self,a):self.a=np.array(a,dtype=np.float32)
        def choose(self,*args):return self.a
    # Count preference vs pressure preference intentionally conflict in public state.
    obs['usage'][0]=[.6,.2,.1,.2]
    choices=[]
    for controls in ([1,-1,-1,-1],[-1,-1,1,-1]):
        po=ASBDPolicy(cfg,agent=Constant(controls));po.counts=np.array([0,2,2,2,2]);po.pressure.virtual_queues[0]=60
        choices.append(po.decide(copy.deepcopy(obs))[0][1])
    assert choices[0]!=choices[1],('continuous action decoder inert',choices)
    # Guard limits candidates, not a universal variance bound under capacity stress.
    balanced=np.array([[.01,.01,.01,.01,i,1] for i in range(25)],float)
    rr,_=rollout(balanced,cfg,'alibaba_cluster_trace','normal',agent,opt,full=True)
    assert rr['metrics']['task_count_variance']<=2
    with tempfile.TemporaryDirectory() as tmp:
        cp=Path(tmp)/'model.pt';save(cp,export(agent,cfg,'alibaba_cluster_trace',opt,{}))
        r1,_=rollout(tasks,cfg,'alibaba_cluster_trace','cpu',agent,opt,full=True)
        r2,_=rollout(tasks,cfg,'alibaba_cluster_trace','cpu',checkpoint=cp,full=True)
        assert r1['tasks']==r2['tasks']
        try:ASBDPolicy(Config(network_delay=99),checkpoint=cp);raise AssertionError('missing config guard')
        except ValueError:pass
    # Resume precisely restores optimizer/targets and next target-noise draw on CPU.
    snapshot=copy.deepcopy(agent.state());rng=torch.get_rng_state();agent.update(all_t[:32]);agent.update(all_t[:32])
    reference=copy.deepcopy(agent.actor.state_dict());restored=TD3(state_dim(cfg));restored.restore(snapshot);torch.set_rng_state(rng)
    restored.update(all_t[:32]);restored.update(all_t[:32]);assert all(torch.equal(reference[k],restored.actor.state_dict()[k]) for k in reference)
    result=dict(status='passed',scenarios=reports,actor_delay_and_gradient=True,target_soft_update=True,action_changes_assignment=True,checkpoint_roundtrip=True,environment_guard=True,next_update_resume_exact_cpu=True,reward_and_count_accounting=True,
        paper_reproduction=False,performance_superiority_established=False,global_balance_guarantee=False)
    write(a.out,result);print('VERIFY PASS '+a.out)
if __name__=='__main__':main()
