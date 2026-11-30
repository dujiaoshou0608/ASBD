"""Public-observation forecasts used by the MOSS potential, not an executor.

Known fixed-duration task releases only. Unexplained occupancy is held, not
assigned an invented release time. Future arrivals/background schedules absent.
"""
import math
import numpy as np
EPS=1e-9


class ResourceCalendar:
    def __init__(self,now,capacity,intervals):
        self.now=now;self.capacity=capacity;self.future=False
        events={now:np.zeros(4)}
        for a,b,r in intervals:
            if b<=now+EPS:continue
            a=max(a,now);self.future=self.future or a>now+EPS
            events.setdefault(a,np.zeros(4));events[a]+=r
            events.setdefault(b,np.zeros(4));events[b]-=r
        self.times=np.array(sorted(events));self.usage=np.cumsum([events[t] for t in self.times],axis=0)

    def clone(self):
        other=object.__new__(ResourceCalendar)
        other.now=self.now;other.capacity=self.capacity;other.future=self.future
        other.times=self.times;other.usage=self.usage
        return other

    def earliest(self,need,duration):
        if np.any(need>self.capacity+EPS):return None
        if not self.future and np.all(self.usage[0]+need<=self.capacity+EPS):
            return self.now,self.now+duration
        good=np.all(self.usage+need<=self.capacity+EPS,axis=1)
        begin=None
        for j,ok in enumerate(good):
            if not ok:begin=None;continue
            if begin is None:begin=float(self.times[j])
            end=float(self.times[j+1]) if j+1<len(good) else math.inf
            if end-begin+EPS>=duration:return begin,begin+duration
        return None

    def add(self,a,b,r):
        times=np.union1d(self.times,[a,b]);indices=np.searchsorted(self.times,times,side='right')-1
        usage=self.usage[indices].copy();usage[(times>=a)&(times<b)]+=r
        self.times=times;self.usage=usage;self.future=self.future or a>self.now+EPS


def cloud_forecast(now,lanes,jobs,delay,speed):
    lanes=np.maximum(lanes,now).copy();times={}
    # The common environment sorts same-tick cloud dispatches by task ID.
    for row in sorted(jobs,key=lambda r:r['id']):
        lane=int(np.argmin(lanes));start=max(float(lanes[lane]),now+delay)
        end=start+row['duration']/speed;lanes[lane]=end
        times[row['id']]=(start,end)
    return lanes,times
