from __future__ import annotations
from dataclasses import dataclass, asdict, field
import hashlib, json, math

VERSION = 'step3-1.0'

@dataclass
class Config:
    capacities: list = field(default_factory=lambda: [[1.,1.,1.,1.] for _ in range(5)])
    speeds: list = field(default_factory=lambda: [1.] * 5)
    cloud_enabled: bool = True
    cloud_slots: int = 2
    cloud_speed: float = 1.
    network_delay: float = 100.
    service_model: str = 'fixed_duration'
    control_interval: float = 1.
    observation_delay: float = 0.
    observation_noise: float = 0.
    observation_missing: float = 0.
    time_scale: float = 100.
    horizon: float | None = None
    max_events: int = 200000
    seed: int = 2026
    time_unit: str = 'unverified_simulation_unit'

    def __post_init__(self):
        if not self.capacities or len(self.speeds) != len(self.capacities):
            raise ValueError('capacities/speeds length mismatch')
        if any(len(c)!=4 or any(not math.isfinite(x) or x<=0 for x in c) for c in self.capacities):
            raise ValueError('four finite positive capacities required per server')
        for x in self.speeds + [self.cloud_speed,self.control_interval,self.time_scale]:
            if not math.isfinite(x) or x <= 0: raise ValueError('speed/interval/scale must be positive')
        if self.cloud_slots < 1 or not isinstance(self.cloud_slots,int): raise ValueError('cloud_slots must be positive integer')
        for x in [self.network_delay,self.observation_delay,self.observation_noise]:
            if not math.isfinite(x) or x<0: raise ValueError('delay/noise invalid')
        if not 0<=self.observation_missing<=1: raise ValueError('missing probability invalid')
        if self.horizon is not None and (not math.isfinite(self.horizon) or self.horizon<=0): raise ValueError('horizon invalid')
        if self.max_events<1: raise ValueError('max_events invalid')
        if self.service_model not in ('fixed_duration','cpu_share'): raise ValueError('unknown service model')

    @classmethod
    def load(cls, path=None, server_m=None, **overrides):
        d=json.load(open(path,encoding='utf8')) if path else {}
        if server_m is not None:
            if path and len(d.get('capacities',[])) != server_m: raise ValueError('server_m conflicts with explicit capacities')
            if not path: d.update(capacities=[[1.]*4 for _ in range(server_m)],speeds=[1.]*server_m)
        d.update({k:v for k,v in overrides.items() if v is not None})
        return cls(**d)

    def dict(self): return asdict(self)
    def signature(self):
        d=self.dict();d.pop('seed');d.pop('horizon');d.pop('max_events')
        return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
