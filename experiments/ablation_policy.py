"""QATD3-MOSS research prototype: queue-aware scoring with bounded balance guard.
Public fixed-duration telemetry only. No original MOSS neural weights, full
potential, convex proxy optimizer, or coordinate sweeps run at inference.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import hashlib
import numpy as np
import torch
from algorithms.qatd3_moss.td3 import TD3
from algorithms.qatd3_moss.pressure import LyapunovOptimizer
from algorithms.qatd3_moss.prediction import ResourceCalendar,EPS
FORMAT='qatd3-moss-score-v1'
from algorithms.qatd3_moss.online_policy import signature

def state_dim(cfg):return len(cfg.capacities)*15+cfg.cloud_slots+10

@dataclass(frozen=True)
class Options:
    max_batch:int=32
    count_slack:int=2
    delay_slack:float=.05 # multiplied by the environment time_scale
    balance_guard:bool=True
    queue_features:bool=True
    def __post_init__(self):
        if self.max_batch<1 or self.count_slack<0 or self.delay_slack<0:raise ValueError('invalid decoder options')
    def dict(self):return asdict(self)

class QATD3MOSSPolicy:
    def __init__(self,config,checkpoint=None,dataset=None,agent=None,options=None,noise=0.,rng=None,random_action=False,fixed=False,ablation="full"):
        self.cfg=config;self.m=len(config.capacities)
        if self.m!=5 or config.service_model!='fixed_duration' or any((config.observation_delay,config.observation_noise,config.observation_missing)):
            raise ValueError('Requires 5 servers, fixed_duration and exact public telemetry')
        if checkpoint:
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if saved['format']!=FORMAT or saved['code_signature']!=signature():raise ValueError('checkpoint/source mismatch')
            if saved['environment_signature']!=config.signature():raise ValueError('environment mismatch')
            if dataset is not None and saved['dataset']!=dataset:raise ValueError('dataset mismatch')
            if options is not None and options.dict()!=saved['options']:raise ValueError('decoder options differ from checkpoint')
            options=Options(**saved['options']);agent=TD3(state_dim(config));agent.actor.load_state_dict(saved['actor'])
        if agent is None and not fixed:raise ValueError('trained checkpoint/agent or explicit fixed-score baseline required')
        self.ablation=ablation
        if ablation not in ('full','fixed_score','no_history','no_queue','no_balance_guard'):raise ValueError(ablation)
        options=options or Options()
        if ablation=='no_queue':options=replace(options,queue_features=False)
        if ablation=='no_balance_guard':options=replace(options,balance_guard=False)
        if ablation=='fixed_score':fixed=True
        self.agent=agent;self.options=options;self.noise=noise;self.rng=rng or np.random.default_rng(2026)
        self.random_action=random_action;self.fixed=fixed;self.pressure=LyapunovOptimizer(self.m)
        self.counts=np.zeros(self.m,dtype=np.int64);self.lanes=np.zeros(config.cloud_slots);self.cloud_jobs=[]
        self.last=None;self.held=None;self.selector_state=None;self.selector_action=None
        self.stats=dict(decisions=0,candidates=0,calendar_queries=0,guard_filtered=0,waits=0,actor_calls=0)
        self.last_diagnostics={}
    def on_tick(self,obs):
        now=float(obs['time'])
        if self.last is not None:
            if now<self.last:raise ValueError('nonmonotone observation')
            if now>self.last and self.ablation!="no_history":self.pressure.update_all(self.held,(now-self.last)/self.cfg.control_interval)
        self.last=now;self.held=np.clip(np.asarray(obs['usage'])/obs['capacity'],0,1)
        self.cloud_jobs=[j for j in self.cloud_jobs if j[2]>now+EPS]
    def context(self,obs):
        now=float(obs['time']);cap=np.asarray(obs['capacity']);known=np.zeros_like(cap);work=np.zeros_like(cap)
        intervals=[[] for _ in range(self.m)];active=np.zeros(self.m)
        for r in obs['active']:
            s=r['target']
            if isinstance(s,(int,np.integer)):
                end=r['start']+r['duration']/obs['speeds'][s]
                if end>now+EPS:
                    need=np.asarray(r['resources']);known[s]+=need;work[s]+=need*(end-now)/cap[s]/self.cfg.time_scale
                    intervals[s].append((now,end,need));active[s]+=1
        if np.any(known>np.asarray(obs['usage'])+1e-7):raise ValueError('active/usage mismatch')
        background=np.maximum(np.asarray(obs['usage'])-known,0)
        calendars=[ResourceCalendar(now,cap[s]-background[s],intervals[s]) for s in range(self.m)]
        count=(self.counts-self.counts.mean())/np.sqrt(self.counts.mean()+1)
        q=self.pressure.virtual_queues/60.
        pending=obs['pending'];dur=np.array([r['duration']/self.cfg.time_scale for r in pending]);age=np.array([(now-r['arrival'])/self.cfg.time_scale for r in pending])
        demand=np.array([r['resources'] for r in pending])
        extra=[len(pending)/32.,float(dur.mean()),float(dur.max()),float(age.mean()),float(age.max()),float(demand[:,0].mean()),float(demand[:,3].mean()),float(obs['cloud_enabled'])]
        lanes=np.maximum(self.lanes-now,0)/self.cfg.time_scale
        # Own in-flight/arrived ledger, not hidden environment records or future jobs.
        queues=[sum(now<j[0] for j in self.cloud_jobs)/32.,sum(j[0]<=now<j[1] for j in self.cloud_jobs)/32.]
        if not self.options.queue_features:work=np.zeros_like(work);lanes=np.zeros_like(lanes);queues=[0.,0.]
        per=np.c_[self.held,q,work,count,active/32.,np.asarray(obs['speeds'])]
        state=np.r_[per.ravel(),lanes,queues,extra].astype(np.float32)
        if state.shape!=(state_dim(self.cfg),) or not np.isfinite(state).all():raise ValueError('bad state')
        return np.clip(state,-20,20),calendars,work
    def decide(self,obs):
        if self.last!=float(obs['time']):self.on_tick(obs)
        if not obs['pending']:return []
        state,calendars,work=self.context(obs);now=float(obs['time']);scale=self.cfg.time_scale;cap=np.asarray(obs['capacity'])
        control=np.zeros(4,np.float32) if self.fixed else self.agent.choose(state,self.noise,self.rng,self.random_action)
        if not self.fixed:self.stats['actor_calls']+=1
        weights=1+control;self.selector_state=state;self.selector_action=control
        # Select oldest pending rows; ID order matches same-tick cloud FCFS semantics.
        rows=sorted(sorted(obs['pending'],key=lambda r:(r['arrival'],r['id']))[:self.options.max_batch],key=lambda r:r['id'])
        actions=[];usage=np.array(obs['usage'],copy=True);calls=0;filtered=0
        for r in rows:
            need=np.asarray(r['resources']);slots=[];scores=[]
            centered=(self.counts-self.counts.mean())/np.sqrt(self.counts.mean()+1)
            for s in range(self.m):
                slot=calendars[s].earliest(need,r['duration']/obs['speeds'][s]);calls+=1
                slots.append(slot)
                if slot is None:scores.append(np.inf);continue
                pressure=float(np.dot(self.pressure.virtual_queues[s]/60.,need/cap[s]))
                workload=float(np.dot(work[s],need/cap[s])) if self.options.queue_features else 0.
                util=usage/cap;delta=need/cap[s]
                balance=2*np.dot(util[s]-util.mean(0),delta)+(1-1/self.m)*np.dot(delta,delta)
                scores.append((slot[1]-r['arrival'])/scale+.03*weights[0]*pressure+.02*weights[1]*workload+.02*weights[2]*centered[s]+.02*weights[3]*balance)
            lane=int(np.argmin(self.lanes));cs=max(float(self.lanes[lane]),now+self.cfg.network_delay);ce=cs+r['duration']/self.cfg.cloud_speed
            scores.append((ce-r['arrival'])/scale if obs['cloud_enabled'] else np.inf)
            ends=np.array([x[1] if x else np.inf for x in slots]+[ce if obs['cloud_enabled'] else np.inf])
            starts=np.array([x[0] if x else np.inf for x in slots])
            # Work-conserving rule inherited in spirit from MOSS.
            immediate=np.flatnonzero(starts<=now+EPS)
            allowed=np.isfinite(ends)
            if len(immediate):
                best=float(ends[immediate].min())
                allowed[:self.m]&=~((starts>now+EPS)&(ends[:self.m]>=best-EPS))
            if allowed.any():
                allowed&=ends<=float(ends[allowed].min())+self.options.delay_slack*scale+EPS
                if self.options.balance_guard:
                    peers=np.flatnonzero(allowed[:self.m] & (starts<=now+EPS))
                    if len(peers):
                        reject=peers[self.counts[peers]>self.counts[peers].min()+self.options.count_slack]
                        allowed[reject]=False;filtered+=len(reject)
                choice=int(np.argmin(np.where(allowed,scores,np.inf)))
            else:choice=-1
            if choice==self.m:
                actions.append((r['id'],'cloud',1.));self.lanes[lane]=ce
                self.cloud_jobs.append((now+self.cfg.network_delay,cs,ce))
            elif choice>=0:
                start,end=slots[choice]
                # Future booking is only a within-batch prediction, never an executor reservation.
                calendars[choice].add(start,end,need)
                if start<=now+EPS:
                    actions.append((r['id'],choice,1.));usage[choice]+=need;self.counts[choice]+=1
                    if self.options.queue_features:work[choice]+=need*(end-now)/cap[choice]/scale
                else:actions.append((r['id'],None,1.));self.stats['waits']+=1
            else:actions.append((r['id'],None,1.));self.stats['waits']+=1
        self.stats['decisions']+=1;self.stats['candidates']+=len(rows)*(self.m+1);self.stats['calendar_queries']+=calls;self.stats['guard_filtered']+=filtered
        self.last_diagnostics=dict(control=control.tolist(),counts=self.counts.tolist(),calendar_queries=calls,guard_filtered=filtered)
        return actions

def make_policy(config,checkpoint=None,**kwargs):return QATD3MOSSPolicy(config,checkpoint=checkpoint,**kwargs)
