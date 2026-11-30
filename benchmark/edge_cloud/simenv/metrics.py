import numpy as np

def summarize(env):
    rs=env.records;done=[r for r in rs if r['status']=='completed'];n=len(rs)
    response=[r['finish']-r['arrival'] for r in done]
    # Network transit is not queueing time. Edge pending wait is included.
    waits=[r['start']-r['arrival']-(env.cfg.network_delay if r['target']=='cloud' else 0.) for r in done]
    counts=[sum(r['target']==i for r in done) for i in range(env.m)]
    util=env.area/env.cap/max(env.time,1e-12)
    timings=[d['seconds']*1000 for d in env.decisions]
    def mean(x):return float(np.mean(x)) if len(x) else None
    return dict(task_count=n,completed=len(done),infeasible=sum(r['status']=='infeasible' for r in rs),
                unfinished=sum(r['status']=='unfinished' for r in rs),completion_rate=len(done)/n if n else 1.,
                avg_response=mean(response),p95_response=float(np.percentile(response,95)) if response else None,
                avg_queue_wait=mean(waits),makespan=max((r['finish'] for r in done),default=0.),
                observation_end=env.time,resource_utilization=util.mean(axis=0).tolist(),
                per_server_resource_utilization=util.tolist(),task_count_variance=float(np.var(counts)),
                cloud_ratio=sum(r['target']=='cloud' for r in rs)/n if n else 0.,
                edge_ratio=sum(isinstance(r['target'],int) for r in rs)/n if n else 0.,
                policy_update_ms_total=sum(u['seconds'] for u in env.policy_updates)*1000,decision_calls=len(timings),decision_ms_mean=mean(timings),decision_ms_total=float(sum(timings)),
                rejected_actions=sum(e['event']=='rejected_capacity' for e in env.events))
