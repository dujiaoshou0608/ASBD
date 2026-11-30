"""Common non-preemptive background reservation for preliminary experiment 2.
All algorithms get the same requested schedule, capacity rule and observations.
Existing jobs are not evicted: realized background can be below the request;
both are logged. The schedule is never supplied to a policy.
"""
import numpy as np
from simenv.core import Environment

class Monitor(Environment):
    def __init__(self,a,cfg,pressure=None):
        self.history=[];self.pressure=pressure
        self.background=np.zeros_like(cfg.capacities,dtype=float)
        self.background_area=np.zeros_like(self.background)
        super().__init__(a,cfg)
    def _process(self):
        self.usage-=self.background;self.background[:]=0
        super()._process()
        p=self.pressure
        if p and p['start']<=self.time<p['end']:
            for sid in p['servers']:
                dim=p['resource'];self.background[sid,dim]=min(
                    p['fraction']*self.cap[sid,dim],max(0.,self.cap[sid,dim]-self.usage[sid,dim]))
        self.usage+=self.background
        if np.any(self.usage>self.cap+1e-8):raise AssertionError('background capacity exceeded')
    def advance(self):
        t=self.time;bg=self.background.copy();super().advance()
        self.background_area+=bg*(self.time-t)
    def _sample(self):
        super()._sample()
        self.history.append(dict(time=self.time,edge_pending=sum(t['status']=='waiting' for t in self.records),
            cloud_queue=sum(t['status']=='cloud_queue' for t in self.records),
            transit=sum(t['status']=='transit' for t in self.records),
            background=self.background.tolist(),usage=self.usage.tolist()))

def summarize_pressure(env,result):
    p=env.pressure
    if p is None:return None
    width=p['window'];end=result['metrics']['observation_end'];windows=[]
    rows=result['tasks']
    # Right-continuous final observation at a repeated timestamp.
    history={h['time']:h for h in env.history};times=sorted(history)
    for left in np.arange(0,end+1e-9,width):
        right=min(left+width,end);dispatch=[r for r in rows if r['dispatch'] is not None and left<=r['dispatch']<left+width]
        before=[t for t in times if t<=left];samples=[history[t] for t in times if left<t<=right]
        if before:samples.insert(0,history[before[-1]])
        counts={'stressed_edge':0,'other_edge':0,'cloud':0}
        for r in dispatch:counts['cloud' if r['target']=='cloud' else 'stressed_edge' if r['target'] in p['servers'] else 'other_edge']+=1
        windows.append(dict(start=float(left),end=float(right),max_pending=max((h['edge_pending']+h['cloud_queue'] for h in samples),default=0),
            dispatch_counts=counts,dispatch_ratios={k:v/len(dispatch) if dispatch else None for k,v in counts.items()}))
    phases={}
    for phase,pred in [('normal',lambda t:t<p['start']),('pressure',lambda t:p['start']<=t<p['end']),('recovery',lambda t:t>=p['end'])]:
        ts=[r for r in rows if pred(r['arrival'])];done=[r for r in ts if r['status']=='completed']
        response=[r['finish']-r['arrival'] for r in done]
        phases[phase]=dict(tasks=len(ts),completed=len(done),mean_response=float(np.mean(response)) if response else None,
            p95_response=float(np.percentile(response,95)) if response else None)
    baseline=[w['max_pending'] for w in windows if w['end']<=p['start']]
    threshold=max(1.,float(np.percentile(baseline,90))) if baseline else 1.
    recovery=None;streak=0
    for w in windows:
        if w['start']<p['end'] or w['end']-w['start']<width-1e-9:continue
        streak=streak+1 if w['max_pending']<=threshold else 0
        if streak==2:recovery=w['end']-p['end'];break
    return dict(requested=p,windows=windows,arrival_phase_metrics=phases,
        backlog_recovery_threshold=threshold,backlog_recovery_time=recovery,
        backlog_recovery_censored=recovery is None,
        recovery_definition='Two full windows at/below max(1, pre-pressure window backlog P90); reports confirmation time, not mechanism stability.',
        realized_background_area=env.background_area.tolist(),
        requested_is_identical_but_realized_background_can_differ=True)
