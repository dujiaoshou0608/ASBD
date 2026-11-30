"""Standalone experiment entry. Exact experiment-table integration is separate."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'train/asbd_edgecloud'))
from runtime import *
from simenv.instances import load_instance

def main():
    p=argparse.ArgumentParser();p.add_argument('--instance',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--scenario',choices=['normal','cpu','memory'],default='normal')
    a=p.parse_args();torch.set_num_threads(1);cfg=Config.load(a.config,seed=a.seed)
    freeze=Path(a.checkpoint).with_name('freeze.json')
    f=json.loads(freeze.read_text(encoding='utf8'))
    if f['checkpoint_sha256']!=digest(a.checkpoint) or f['environment_code']!=environment_hashes() or f['runtime_code']!=signature() or f.get('deployment_train_code', f['contract']['train_code'])!=code_hashes():raise ValueError('frozen code/environment/model changed')
    tasks,meta=load_instance(a.instance)
    if meta['dataset']!=f['dataset']:raise ValueError('dataset mismatch')
    result,_=rollout(tasks,cfg,meta['dataset'],a.scenario,checkpoint=a.checkpoint,balance_weight=f['contract']['args']['balance_weight'],full=True)
    result.update(instance_sha256=digest(a.instance),instance_metadata=meta,freeze=f)
    write(a.out,result);print('RUN COMPLETE '+a.out)
if __name__=='__main__':main()
