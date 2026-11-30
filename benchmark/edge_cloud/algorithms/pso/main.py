"""Step3 policy entry. Execution belongs to simenv.Environment."""
from simenv.policies import create_policy

def make_policy(config, checkpoint=None, **kwargs):
    return create_policy('pso', config, checkpoint, **kwargs)

def get_idx_list(*args, **kwargs):
    raise RuntimeError("Legacy full-batch get_idx_list is retired; use benchmark/edge_cloud/main.py --manifest ...")
