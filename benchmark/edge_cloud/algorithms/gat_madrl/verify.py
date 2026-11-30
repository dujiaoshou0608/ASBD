"""Deterministic mechanism checks. Does NOT verify convergence or paper curves."""
import json,tempfile
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .environment import UAVEnvironment,tensors
from .learner import Learner
from .physics import energy_and_delay
from .train import save_actor,load_actor


def main():
    torch.set_num_threads(1);torch.manual_seed(72);np.random.seed(72)
    c=Config(n_min=2,n_max=5,hidden=16,message_dim=4,feature_dim=4,batch_size=8,replay_capacity=64)
    learner=Learner(c);env=UAVEnvironment(c);report={}
    obs=env.reset(3);u,i,m=tensors(obs)
    with torch.no_grad():out=learner.actor(u,i,m)
    assert torch.isfinite(out['vector']).all()
    assert torch.allclose(out['physical']['shares'].sum(1),torch.ones(1))
    assert (out['physical']['offload']>=0).all() and (out['physical']['offload']<=1).all()
    en,delay=energy_and_delay(out['physical'],m,c)
    assert float(delay.max())<=c.dt+1e-5
    report['feasible_actions_and_latency']=True
    # Independent local-only Eq. (9) calculation.
    physical=dict(out['physical']);physical['offload']=torch.zeros_like(physical['offload'])
    got,_=energy_and_delay(physical,m,c)
    expected=c.efficiency*(c.cycles*obs[1][:,5]*c.bits_max/c.slots)**3/c.dt**2*obs[2]
    np.testing.assert_allclose(got[0].numpy(),expected,rtol=2e-6)
    report['local_energy_formula']=True
    # Active ID reordering must reorder ID actions and leave UAV action unchanged.
    perm=torch.tensor([4,2,0,3,1]);inv=torch.argsort(perm)
    with torch.no_grad():permuted=learner.actor(u,i[:,perm],m[:,perm])
    torch.testing.assert_close(out['motion'],permuted['motion'],rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(out['physical']['offload'],permuted['physical']['offload'][:,inv],rtol=1e-5,atol=1e-6)
    report['permutation_equivariance']=True
    # Inactive padded observations cannot change active outputs.
    corrupt=i.clone();corrupt[~m]=1000
    with torch.no_grad():masked=learner.actor(u,corrupt,m)
    torch.testing.assert_close(out['vector'],masked['vector'])
    report['inactive_mask_isolation']=True
    # Actor alone supports unseen population beyond critic's fixed training cap.
    u2=u; i2=i.repeat(1,2,1);m2=m.repeat(1,2)
    with torch.no_grad():larger=learner.actor(u2,i2,m2)
    assert larger['physical']['offload'].shape==(1,10)
    report['variable_population_actor']=True
    # Fill transitions across variable N and include terminal transitions.
    for _ in range(2):
        obs=env.reset()
        for t in range(c.slots):
            with torch.no_grad():a=learner.actor(*tensors(obs),noise_std=.2)
            nxt,r,d,info=env.step(a);learner.replay.add(obs,a['vector'][0].numpy(),r,nxt,d);obs=nxt
    before={k:v.clone() for k,v in learner.actor.state_dict().items()}
    old_target={k:v.clone() for k,v in learner.target_actor.state_dict().items()}
    stats=learner.update();assert stats and all(np.isfinite(list(stats.values())))
    assert any(not torch.equal(before[k],v) for k,v in learner.actor.state_dict().items())
    for name,module in [('id_message',learner.actor.id_message),('uav_feature',learner.actor.uav_feature),('id_feature',learner.actor.id_feature),('attention',learner.actor.attention),('motion',learner.actor.motion_head),('cpu',learner.actor.cpu_head),('offload',learner.actor.offload_head)]:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()),name
    for k,v in learner.target_actor.state_dict().items():
        torch.testing.assert_close(v,old_target[k]*(1-c.tau_actor)+learner.actor.state_dict()[k]*c.tau_actor)
    report['joint_actor_gradients_and_soft_targets']=True
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'model.pt';save_actor(learner.actor,c,path,1,{})
        restored,_=load_actor(path)
        with torch.no_grad():
            torch.testing.assert_close(learner.actor(u,i,m)['vector'],restored(u,i,m)['vector'],rtol=0,atol=0)
    report['strict_checkpoint_roundtrip']=True
    # Replaying same sampled batch after state restore must give identical update.
    import copy
    state=copy.deepcopy(learner.state_dict());rng=np.random.get_state()
    learner.update();second=Learner(c);second.load_state_dict(state);np.random.set_state(rng);second.update()
    for x,y in zip(learner.actor.parameters(),second.actor.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
    report['resume_next_update_equivalence']=True
    report['status']='passed';report['paper_numerical_results_reproduced']=False
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
