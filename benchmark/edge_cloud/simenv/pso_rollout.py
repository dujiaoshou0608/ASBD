"""Private PSO scoring acceleration; never use for the outer experiment.
Fixed destinations, zero telemetry noise/delay, no policy on_tick required.
Only idle control ticks are omitted. Real arrival/completion/transit events remain.
Conservatively fall back when the original max_events limit might be reached.
"""
import math
from .core import Environment

class RolloutEnvironment(Environment):
    def advance(self):
        # Under a fixed target plan, admission can change only at real events.
        # Temporarily suppress control ticks in the base engine's advance only.
        # All service, capacity, cloud, horizon and metric logic stays authoritative.
        cfg = self.cfg
        original = cfg.control_interval
        safe_bound = math.ceil(self.horizon / original) + 4 * len(self.records) + 10
        if safe_bound >= cfg.max_events:
            return super().advance()
        cfg.control_interval = max(self.horizon + original, original)
        try:
            return super().advance()
        finally:
            cfg.control_interval = original
