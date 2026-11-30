"""FCFS entry used by the published comparison runners."""
from .policy import OriginalIntentPolicy

def make_policy(config, checkpoint=None, **kwargs):
    if checkpoint is not None:
        raise ValueError('FCFS has no checkpoint')
    return OriginalIntentPolicy(config, 'fcfs')
