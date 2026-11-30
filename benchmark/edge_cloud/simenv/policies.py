"""Online adaptations: pending tasks only. No hidden greedy assignment in evaluator."""
import math
import numpy as np

class SimplePolicy:
    def __init__(self,name='fcfs',seed=2026,**kwargs):self.name=name;self.rng=np.random.default_rng(seed)
    def decide(self,obs):
        tasks=sorted(obs['pending'],key=lambda r:(r['arrival'],r['id']))
        if self.name=='hrrn':tasks.sort(key=lambda r:(-((obs['time']-r['arrival'])/r['duration']+1),r['arrival'],r['id']))
        if self.name=='random':self.rng.shuffle(tasks)
        usage=obs['usage'].copy();actions=[]
        for r in tasks:
            valid=np.flatnonzero(np.all(usage+r['resources']<=obs['capacity']+1e-9,axis=1)).tolist()
            if self.name=='all_cloud':target='cloud' if obs['cloud_enabled'] else None
            elif self.name=='random':
                options=valid+(['cloud'] if obs['cloud_enabled'] else [])
                target=options[int(self.rng.integers(len(options)))] if options else None
            elif valid:
                # Declared multi-server adaptation: lowest normalized reservation, deterministic tie break.
                target=min(valid,key=lambda sid:(float(np.mean(usage[sid]/obs['capacity'][sid])),sid))
            elif obs['cloud_enabled'] and not np.any(np.all(np.array(r['resources'])<=obs['capacity']+1e-9,axis=1)):target='cloud'
            else:target=None
            if isinstance(target,int):usage[target]+=r['resources']
            actions.append((r['id'],target))
        return actions

# Step4: one authoritative implementation, shared by every entry point.
from algorithms.moss.online_policy import MOSSPolicy

from algorithms.pso.online_adapter import PSOPermutationPolicy as PSOPolicy


def create_policy(name,config,checkpoint=None,**kwargs):
    # HPRS_FACTORY_V1
    if name == 'hprs':
        from algorithms.hprs.main import make_policy
        hprs_kwargs = dict(kwargs)
        hprs_kwargs.setdefault('seed', config.seed)
        return make_policy(config, checkpoint=checkpoint, **hprs_kwargs)
    if name in ('fcfs','hrrn','random','all_cloud'):return SimplePolicy(name,seed=config.seed)
    if name=='moss':
        return MOSSPolicy(config,seed=config.seed,checkpoint=checkpoint,**kwargs)
    if name=='pso':return PSOPolicy(config,seed=config.seed,**kwargs)
    if name == 'psnet':
        from algorithms.psnet.online_adapter import (
            PSNETAlignedPolicy,
            TrainedPSNETPolicy,
        )

        # 保留原先专门用于口径验证的调用方式。
        if kwargs.get("verification_only", False):
            return PSNETAlignedPolicy(config, checkpoint, **kwargs)

        kwargs.pop("verification_only", None)
        return TrainedPSNETPolicy(config, checkpoint, **kwargs)
    if name=='gat_madrl':
        from algorithms.gat_madrl.cloud_agent import load_policy
        return load_policy(config,checkpoint,**kwargs)
    raise ValueError('unsupported algorithm: '+name)
