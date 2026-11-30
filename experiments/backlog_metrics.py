import math
def queue_intervals(rows):
 ints=[]
 for r in rows:
  if r['status']!='completed':raise ValueError('Incomplete task')
  a,d,s,f=[float(r[k]) for k in ('arrival','dispatch','start','finish')]
  if not all(math.isfinite(v) for v in (a,d,s,f)) or not 0<=a<=d<=s<=f:raise ValueError('Invalid task times')
  if d>a:ints.append((a,d))
  if r['target']=='cloud':
   ready=float(r['ready'])
   if not d<=ready<=s:raise ValueError('Invalid cloud queue times')
   if s>ready:ints.append((ready,s))
  elif abs(s-d)>1e-7:raise ValueError('Unexpected edge reservation semantics')
 return ints

def interval_stats(ints,left,right):
 if right<left:raise ValueError('Reversed interval')
 if right==left:return dict(mean=0.,area=0.,peak=0)
 ev={left:0,right:0};area=0.
 for a,b in ints:
  lo=max(left,a);hi=min(right,b)
  if hi>lo:area+=hi-lo;ev[lo]=ev.get(lo,0)+1;ev[hi]=ev.get(hi,0)-1
 current=peak=0
 for t in sorted(ev):
  current+=ev[t]
  if t<right:peak=max(peak,current)
 assert current==0
 return dict(mean=area/(right-left),area=area,peak=peak)

def zeros(ints,T,C):
 events={T:0,C:0}
 for a,b in ints:
  lo=max(a,T);hi=min(b,C)
  if hi>lo:events[lo]=events.get(lo,0)+1;events[hi]=events.get(hi,0)-1
 current=0;first=None
 for t in sorted(events):
  current+=events[t]
  if current==0 and first is None:first=t
 sustained=max([T]+[min(b,C) for a,b in ints if b>T and a<C])
 return first,sustained

