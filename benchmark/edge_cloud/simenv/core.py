"""Single execution engine. Policies see arrived tasks and sampled server telemetry only.

fixed_duration: reservations last duration/speed, independent of CPU weights.
cpu_share: explicit synthetic calibration work=cpu*duration; positive CPU required.
CPU is a reservation for admission, and an elastic share for service in cpu_share.
I/O, bandwidth, RAM are fixed reservations, NOT bytes or transfer sizes.
Cloud: finite FCFS slots, delay is one TOTAL fixed transport delay before cloud queue.
"""
import copy, math, time
from collections import deque
import numpy as np
from .config import VERSION

EPS=1e-9
TERMINAL={'completed','infeasible','unfinished'}

class Environment:
    def __init__(self, tasks, config):
        self.cfg=config
        a=np.array(tasks,dtype=np.float64,copy=True)
        if a.size==0: a=np.empty((0,6))
        if a.ndim!=2 or a.shape[1]!=6 or not np.isfinite(a).all(): raise ValueError('tasks must be finite N x 6')
        if np.any(a[:,:5]<0) or np.any(a[:,5]<=0): raise ValueError('invalid resource/arrival/duration')
        if config.service_model=='cpu_share' and np.any(a[:,0]<=0): raise ValueError('cpu_share requires positive cpu; zero cpu needs separate service model')
        self.rows=a; self.cap=np.array(config.capacities,float);self.m=len(self.cap)
        self.usage=np.zeros_like(self.cap);self.area=np.zeros_like(self.cap)
        self.time=0.;self.events=[];self.decisions=[];self.policy_updates=[];self.records=[];self.rng=np.random.default_rng(config.seed)
        self.steps=0;self.telemetry=deque();self.stop_reason=None
        self.horizon=config.horizon or (float(a[:,4].max())+float(a[:,5].sum())*max(1.,1/min(config.speeds),1/config.cloud_speed)+config.network_delay+10*config.control_interval if len(a) else 1.)
        for i,row in enumerate(a):
            self.records.append(dict(id=i,arrival=float(row[4]),duration=float(row[5]),resources=row[:4].tolist(),status='future',target=None,start=None,finish=None,dispatch=None,ready=None,weight=1.,remaining=float(row[5]*(row[0] if config.service_model=='cpu_share' else 1)),reason=None))
        self._process();self._sample()

    def _event(self,kind,r,**extra): self.events.append(dict(time=self.time,event=kind,task_id=r['id'],**extra))
    def done(self): return all(r['status'] in TERMINAL for r in self.records)
    def _running(self,sid): return [r for r in self.records if r['status']=='running' and r['target']==sid]
    def _rates(self):
        rates={}
        for sid in range(self.m):
            rs=self._running(sid)
            if self.cfg.service_model=='cpu_share' and rs:
                w=np.array([math.sqrt(r['weight']*r['resources'][0]) for r in rs]);shares=self.cap[sid,0]*w/w.sum()
                for r,s in zip(rs,shares): rates[r['id']]=float(s*self.cfg.speeds[sid])
            else:
                for r in rs: rates[r['id']]=self.cfg.speeds[sid]
        for r in self._running('cloud'):
            rates[r['id']]=self.cfg.cloud_speed*(r['resources'][0] if self.cfg.service_model=='cpu_share' else 1.)
        return rates
    def _start(self,r,target):
        r.update(status='running',target=target,start=self.time)
        if target!='cloud': self.usage[target]+=r['resources']
        self._event('start',r,target=target)
    def _process(self):
        for r in self.records:
            if r['status']=='running' and r['remaining']<=EPS:
                if r['target']!='cloud':
                    self.usage[r['target']]-=r['resources'];self.usage[np.abs(self.usage)<EPS]=0
                r.update(status='completed',finish=self.time,remaining=0.)
                self._event('complete',r,target=r['target'])
        for r in self.records:
            if r['status']=='future' and r['arrival']<=self.time+EPS:
                r['status']='waiting';self._event('arrival',r)
                if not self.cfg.cloud_enabled and not np.any(np.all(np.array(r['resources'])<=self.cap+EPS,axis=1)):
                    r.update(status='infeasible',reason='exceeds_every_edge_capacity');self._event('infeasible',r,reason=r['reason'])
            if r['status']=='transit' and r['ready']<=self.time+EPS:
                r['status']='cloud_queue';self._event('cloud_queue',r)
        q=sorted((r for r in self.records if r['status']=='cloud_queue'),key=lambda r:(r['ready'],r['dispatch'],r['id']))
        for r in q[:max(0,self.cfg.cloud_slots-len(self._running('cloud')))]:self._start(r,'cloud')
        if np.any(self.usage>self.cap+EPS) or np.any(self.usage<-EPS):raise AssertionError('resource conservation failed')
    def _sample(self):
        self.telemetry.append((self.time,self.usage.copy(),len(self._running('cloud')),sum(r['status']=='cloud_queue' for r in self.records),[copy.deepcopy(r) for r in self.records if r['status']=='running']))
        cutoff=self.time-self.cfg.observation_delay
        while len(self.telemetry)>1 and self.telemetry[1][0]<=cutoff+EPS:self.telemetry.popleft()
    def observe(self):
        cutoff=self.time-self.cfg.observation_delay
        eligible=[s for s in self.telemetry if s[0]<=cutoff+EPS]
        if eligible: ts,u,busy,queued,active=eligible[-1];u=u.copy();mask=np.ones_like(u,dtype=bool)
        else: ts=None;u=np.zeros_like(self.cap);busy=queued=None;active=[];mask=np.zeros_like(u,dtype=bool)
        noise_rng=np.random.default_rng(np.random.SeedSequence([self.cfg.seed,int(math.floor((self.time+EPS)/self.cfg.control_interval))]))
        if self.cfg.observation_noise:u=np.clip(u+noise_rng.normal(0,self.cfg.observation_noise,u.shape)*self.cap,0,self.cap)
        if self.cfg.observation_missing: mask &= noise_rng.random(u.shape)>=self.cfg.observation_missing
        # Missing means unknown; conservative capacity occupancy, accompanied by validity mask.
        u=np.where(mask,u,self.cap)
        pending=[copy.deepcopy(r) for r in self.records if r['status']=='waiting']
        # No future rows, no exact live remaining-work or exact-feasibility mask exposed.
        return dict(time=self.time,pending=pending,active=[{k:v for k,v in r.items() if k not in ('remaining','finish')} for r in active],usage=u,capacity=self.cap.copy(),valid=mask,sample_time=ts,
                    cloud_busy=busy,cloud_queue=queued,cloud_enabled=self.cfg.cloud_enabled,
                    cloud_slots=self.cfg.cloud_slots,network_delay=self.cfg.network_delay,
                    speeds=list(self.cfg.speeds),cloud_speed=self.cfg.cloud_speed,service_model=self.cfg.service_model,
                    time_scale=self.cfg.time_scale)
    def apply(self,actions):
        seen=set()
        for action in actions:
            if len(action) not in (2,3):raise ValueError('action=(task_id, target[, weight])')
            i,target=action[:2];weight=float(action[2]) if len(action)==3 else 1.
            if not isinstance(i,(int,np.integer)) or not 0<=i<len(self.records):raise ValueError('invalid task id')
            if i in seen:raise ValueError('duplicate task action')
            seen.add(i);r=self.records[i]
            if r['status']!='waiting':raise ValueError('task not waiting or not arrived')
            if not math.isfinite(weight) or weight<=0:raise ValueError('invalid CPU weight')
            if target is None:continue
            if target=='cloud':
                if not self.cfg.cloud_enabled:raise ValueError('cloud disabled')
                r.update(target='cloud',status='transit',dispatch=self.time,ready=self.time+self.cfg.network_delay,weight=weight)
                self._event('dispatch',r,target='cloud')
            else:
                if not isinstance(target,(int,np.integer)) or not 0<=target<self.m:raise ValueError('invalid server')
                if np.any(self.usage[target]+r['resources']>self.cap[target]+EPS):
                    self._event('rejected_capacity',r,target=int(target));continue
                r.update(dispatch=self.time,weight=weight);self._start(r,int(target))
        self._process();self._sample()
    def advance(self):
        if self.done():return
        self.steps+=1
        if self.steps>self.cfg.max_events:return self.stop('max_events')
        rates=self._rates()
        candidates=[(math.floor((self.time+EPS)/self.cfg.control_interval)+1)*self.cfg.control_interval,self.horizon]
        candidates += [r['arrival'] for r in self.records if r['status']=='future']
        candidates += [r['ready'] for r in self.records if r['status']=='transit']
        candidates += [self.time+r['remaining']/rates[r['id']] for r in self.records if r['status']=='running']
        nxt=min(x for x in candidates if x>self.time+EPS) if self.time<self.horizon-EPS else self.time
        nxt=min(nxt,self.horizon);dt=nxt-self.time
        if dt<=EPS:return self.stop('horizon')
        actual=self.usage.copy()
        if self.cfg.service_model=='cpu_share':
            for sid in range(self.m):actual[sid,0]=self.cap[sid,0] if self._running(sid) else 0.
        self.area+=actual*dt
        for r in self.records:
            if r['status']=='running':r['remaining']-=rates[r['id']]*dt
        self.time=nxt;self._process();self._sample()
        if self.time>=self.horizon-EPS and not self.done():self.stop('horizon')
    def stop(self,reason):
        self.stop_reason=reason
        for r in self.records:
            if r['status'] not in TERMINAL:r.update(status='unfinished',reason=reason);self._event('unfinished',r,reason=reason)
    def run(self,policy):
        start=time.perf_counter()
        while not self.done():
            obs=self.observe()
            if hasattr(policy,'on_tick'):
                t_update=time.perf_counter();policy.on_tick(obs)
                self.policy_updates.append(dict(time=self.time,seconds=time.perf_counter()-t_update))
            if obs['pending']:
                t=time.perf_counter();actions=policy.decide(obs)
                elapsed=time.perf_counter()-t
                self.decisions.append(dict(time=self.time,pending=len(obs['pending']),seconds=elapsed))
                self.apply(actions)
            self.advance()
        return self.result(time.perf_counter()-start)
    def result(self,wall_seconds=0.):
        from .metrics import summarize
        return dict(version=VERSION,config=self.cfg.dict(),environment_signature=self.cfg.signature(),
                    metrics=summarize(self),tasks=copy.deepcopy(self.records),events=self.events,
                    decisions=self.decisions,policy_updates=self.policy_updates,wall_seconds=wall_seconds,stop_reason=self.stop_reason)
