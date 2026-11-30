"""Documented corrected online translations of the supplied cloud-edge baselines.
Not byte-for-byte reproductions. See README.md for every semantic decision.
"""
import math
import numpy as np

VERSION = 'original-intent-online-v1'

class OriginalIntentPolicy:
    def __init__(self, config, name):
        if name not in ('fcfs', 'hrrn'):
            raise ValueError(name)
        if config.service_model != 'fixed_duration' or any((config.observation_delay, config.observation_noise, config.observation_missing)):
            raise ValueError('Requires fixed_duration and exact current telemetry')
        if not all(s == config.cloud_speed for s in config.speeds):
            raise ValueError('Original time comparison assumes equal edge/cloud execution speeds')
        self.cfg, self.name = config, name
        self.contract = dict(version=VERSION, algorithm=name,
            server_rule='first feasible server in fixed ID order; no load ranking',
            cloud_rule='next observed edge completion vs total network delay; cloud queue not predicted',
            priority='arrival/id, no backfill' if name=='fcfs' else 'highest dynamic response ratio among feasible tasks',
            provenance='corrected translation, not exact source reproduction')

    def decide(self, obs):
        now = float(obs['time'])
        tasks = sorted(obs['pending'], key=lambda r:(r['arrival'],r['id']))
        if any(r['arrival'] > now + 1e-9 or r['duration'] <= 0 for r in tasks):
            raise ValueError('Invalid pending task')
        cap = np.asarray(obs['capacity'], dtype=float)
        usage = np.asarray(obs['usage'], dtype=float).copy()
        active = [dict(r) for r in obs['active'] if r['target'] != 'cloud']
        actions = []
        def feasible(r):
            return np.flatnonzero(np.all(usage + np.asarray(r['resources']) <= cap + 1e-9, axis=1)).tolist()
        def priority(r):
            return (-(1.0+(now-r['arrival'])/r['duration']),r['arrival'],r['id'])
        while tasks:
            if self.name == 'fcfs':
                task = tasks[0]
            else:
                candidates = [r for r in tasks if feasible(r)]
                task = min(candidates if candidates else tasks, key=priority)
            valid = feasible(task)
            if valid:
                sid = int(valid[0])
                usage[sid] += task['resources']
                active.append(dict(task, target=sid, start=now))
                actions.append((task['id'],sid));tasks.remove(task)
                continue
            physically_possible = np.any(np.all(np.asarray(task['resources']) <= cap + 1e-9,axis=1))
            finishes = [r['start']+r['duration']/self.cfg.speeds[int(r['target'])] for r in active]
            finishes = [t for t in finishes if t > now+1e-9]
            # No private future state: do not guess when external background pressure ends.
            next_finish = min(finishes) if finishes else None
            send_cloud = (not physically_possible or
                (next_finish is not None and next_finish >= now + obs['network_delay']))
            if obs['cloud_enabled'] and send_cloud:
                actions.append((task['id'],'cloud'));tasks.remove(task)
                continue
            # FCFS never skips its blocked head. HRRN reaches here only when none fits.
            break
        return actions
