"""Original whole-batch PSNET inference. Not a simenv online policy."""
from pathlib import Path
from .reproduction import load_checkpoint, infer, validate_tasks

def get_idx_list(task_list, dataset, delay, checkpoint=None):
    # Input contract matches the original API: six columns, timestamp already preprocessed.
    path = Path(checkpoint) if checkpoint else Path(__file__).parent/'model_reproduction'/dataset/'psnet.ckpt'
    model, cfg, metadata = load_checkpoint(path, 'cpu')
    if metadata['dataset'] != dataset or float(cfg.delay) != float(delay):
        raise ValueError('Checkpoint dataset/delay mismatch')
    tasks = validate_tasks(task_list)
    return infer(model, cfg, tasks)[0:2]

def make_policy(config, checkpoint=None, **kwargs):
    from simenv.policies import create_policy
    return create_policy('psnet', config, checkpoint, **kwargs)
