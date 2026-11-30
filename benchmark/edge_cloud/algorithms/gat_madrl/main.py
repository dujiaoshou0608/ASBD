"""Public entry for the explicitly labelled cloud C-MADDPG adaptation."""
from .cloud_agent import load_policy

def make_policy(config,checkpoint=None,**kwargs):
    return load_policy(config,checkpoint,**kwargs)

def get_idx_list(*args,**kwargs):
    raise RuntimeError('Use the common simenv policy interface; batch get_idx_list is unsupported')
