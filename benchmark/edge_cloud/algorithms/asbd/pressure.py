"""Leaky historical utilization feedback; not a Lyapunov stability theorem."""
from __future__ import annotations
import math
import numpy as np


class LyapunovOptimizer:
    def __init__(self, n_servers, resource_dim=4, target_utilization=.72,
                 v_min=.30, v_max=6., lambda_v=1., queue_decay=.02,
                 max_queue=60.):
        self.n_servers = int(n_servers)
        self.resource_dim = int(resource_dim)
        self.target_utilization = float(target_utilization)
        self.v_min, self.v_max = float(v_min), float(v_max)
        self.lambda_v, self.queue_decay = float(lambda_v), float(queue_decay)
        self.max_queue = float(max_queue)
        vals = [target_utilization, v_min, v_max, lambda_v, queue_decay, max_queue]
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("pressure parameters must be finite")
        if self.n_servers < 1 or self.resource_dim < 1:
            raise ValueError("positive server/resource dimensions required")
        if not 0 <= target_utilization <= 1 or not 0 <= queue_decay < 1:
            raise ValueError("invalid target or decay")
        if not 0 < v_min <= v_max or lambda_v < 0 or max_queue <= 0:
            raise ValueError("invalid pressure bounds")
        self.virtual_queues = np.zeros((self.n_servers, self.resource_dim))

    def update_queue(self, sid, resource_usage, elapsed=1.):
        """Integrate held utilization for elapsed control intervals.

        dq/dt = log(1-decay)*q + (u-target).
        Projection keeps q in [0,max_queue]. Splitting an unchanged observation
        interval gives the same result (including projection at the boundaries).
        """
        u = np.asarray(resource_usage, float)
        if u.shape != (self.resource_dim,) or not np.isfinite(u).all():
            raise ValueError("finite normalized utilization vector required")
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("elapsed must be finite and nonnegative")
        rate = -math.log1p(-self.queue_decay)
        decay = math.exp(-rate * elapsed)
        gain = -math.expm1(-rate * elapsed) / rate if rate else elapsed
        self.virtual_queues[sid] = np.clip(
            decay * self.virtual_queues[sid] +
            gain * (np.clip(u, 0., 1.) - self.target_utilization),
            0., self.max_queue)

    def update_all(self, resource_usage_matrix, elapsed=1.):
        u = np.asarray(resource_usage_matrix, float)
        if u.shape != self.virtual_queues.shape or not np.isfinite(u).all():
            raise ValueError("utilization matrix shape/value mismatch")
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("elapsed must be finite and nonnegative")
        if elapsed == 0:
            return
        rate = -math.log1p(-self.queue_decay)
        decay = math.exp(-rate * elapsed)
        gain = -math.expm1(-rate * elapsed) / rate if rate else elapsed
        self.virtual_queues[:] = np.clip(
            decay * self.virtual_queues + gain * (np.clip(u,0.,1.)-self.target_utilization),
            0.,self.max_queue)

    def update_with_assignment(self, *args, **kwargs):
        raise RuntimeError("Step4: tentative assignments must not mutate historical pressure")

    def get_queue(self, sid):
        return self.virtual_queues[int(sid)].copy()

    def get_pressure(self, sid):
        return float(np.linalg.norm(self.virtual_queues[int(sid)]) /
                     np.sqrt(self.resource_dim))

    def get_adaptive_v(self, sid):
        return float(self.v_min + (self.v_max-self.v_min) *
                     np.exp(-self.lambda_v*self.get_pressure(sid)))

    def get_all_adaptive_v(self):
        return self.v_min + (self.v_max-self.v_min) * np.exp(
            -self.lambda_v*np.linalg.norm(self.virtual_queues,axis=1)/np.sqrt(self.resource_dim))

    def compute_queue_penalty(self, sid, normalized_demand):
        r = np.asarray(normalized_demand, float)
        if r.shape != (self.resource_dim,) or not np.isfinite(r).all() or np.any(r < 0):
            raise ValueError("finite nonnegative normalized demand required")
        return float(self.virtual_queues[sid] @ r / self.get_adaptive_v(sid))
