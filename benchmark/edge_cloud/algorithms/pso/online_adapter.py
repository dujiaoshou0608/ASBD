"""Online permutation + first-fit cloud-edge adaptation.
Search core follows supplied source. Legacy fitness is unavailable; local scoring
uses public Environment semantics with explicit occupancy approximations.
Outer task execution/metrics remain exclusively in the shared Environment.
"""
import numpy as np
from .permutation_core import PermutationPSO

class PSOPermutationPolicy:
    def __init__(self,config,seed=None,particles=50,iterations=300,**kwargs):
        if kwargs:raise TypeError('Unknown PSO options: '+str(sorted(kwargs)))
        self.cfg=config;self.rng=np.random.RandomState(config.seed if seed is None else seed)
        self.searcher=PermutationPSO(particles,iterations);self.last_search=None
        self.contract=dict(implementation='permutation-firstfit-online-v1',particles=particles,iterations=iterations,
            input='all arrived pending tasks; no 32-task truncation',
            decoding='first feasible edge by index using observed residual capacity; else cloud; wait if cloud disabled',
            fitness='public local rollout: mean response + makespan + 1e6*(unfinished+infeasible)',
            occupancy_estimate='observed edge occupancy held for one control interval; existing cloud backlog not modeled',
            legacy_fitness_reproduced=False)
    @staticmethod
    def decode(tasks,order,capacity,usage,cloud_enabled):
        use=np.array(usage,dtype=float,copy=True);actions=[]
        for i in order:
            r=tasks[int(i)];need=np.asarray(r['resources'],float)
            valid=np.flatnonzero(np.all(use+need<=capacity+1e-9,axis=1))
            target=int(valid[0]) if len(valid) else ('cloud' if cloud_enabled else None)
            if isinstance(target,int):use[target]+=need
            actions.append((int(r['id']),target))
        return actions
    def decide(self,obs):
        from simenv.config import Config
        from simenv.pso_rollout import RolloutEnvironment
        tasks=sorted(obs['pending'],key=lambda r:(r['arrival'],r['id']))
        if not tasks:return []
        if any(r['arrival']>obs['time']+1e-9 for r in tasks):raise ValueError('future task in PSO input')
        if len(tasks)==1:
            # Only one possible ordering: no search can change its decoded action.
            self.last_search=dict(trivial_single_task=True,unique_scores=0)
            return self.decode(tasks,[0],obs['capacity'],obs['usage'],obs['cloud_enabled'])
        rows=[];background=[]
        for sid,u in enumerate(obs['usage']):
            if np.any(u>0):
                u=u.copy()
                if self.cfg.service_model=='cpu_share':u[0]=max(u[0],min(1e-6,obs['capacity'][sid,0]))
                rows.append(list(u)+[0.,self.cfg.control_interval]);background.append((len(rows)-1,sid))
        offset=len(rows)
        rows += [r['resources']+[0.,r['duration']] for r in tasks]
        id_to_local={int(r['id']):offset+i for i,r in enumerate(tasks)}
        def evaluate(order):
            actions=self.decode(tasks,order,obs['capacity'],obs['usage'],obs['cloud_enabled'])
            local=[(id_to_local[i],dest) for i,dest in actions]
            cfg=Config(**{**self.cfg.dict(),'observation_delay':0.,'observation_noise':0.,'observation_missing':0.,'horizon':None})
            env=RolloutEnvironment(rows,cfg);env.apply(background)
            class Plan:
                def decide(self,o):
                    pending={r['id'] for r in o['pending']}
                    return [(i,d) for i,d in local if i in pending]
            ms=env.run(Plan())['metrics']
            return (ms['avg_response'] or 0)+ms['makespan']+1e6*(ms['unfinished']+ms['infeasible'])
        order,value,details=self.searcher.search(len(tasks),evaluate,self.rng)
        self.last_search=dict(**details,score=value,trivial_single_task=False)
        return self.decode(tasks,order,obs['capacity'],obs['usage'],obs['cloud_enabled'])
