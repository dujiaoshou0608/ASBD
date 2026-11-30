"""Explicit freeze, then guarded export. No silent overwrite of another model."""
from __future__ import annotations
import argparse,datetime,shutil
from runtime import *

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default=str(ROOT/'train/outputs_asbd'));p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--datasets',nargs='+',default=['alibaba_cluster_trace']);p.add_argument('--config',default=str(ROOT/'train/config.json'))
    p.add_argument('--freeze',action='store_true',help='Record immutable selected model/config/code evidence before export')
    a=p.parse_args();cfg=Config.load(a.config,seed=a.seed);planned=[]
    for ds in a.datasets:
        folder=Path(a.out)/('seed_'+str(a.seed))/ds/'asbd';src=folder/'asbd.pt'
        saved=torch.load(src,map_location='cpu',weights_only=True);ASBDPolicy(cfg,checkpoint=src,dataset=ds)
        summary=json.loads((folder/'summary.json').read_text(encoding='utf8'))
        contract=saved['metadata']['contract']
        if summary['status']!='completed' or summary['checkpoint_sha256']!=digest(src):raise ValueError('completed selected model mismatch')
        if contract['environment_code']!=environment_hashes() or contract['train_code']!=code_hashes():raise ValueError('environment/trainer source changed since training')
        for item in contract['train']+contract['validation']:
            if digest(item['path'])!=item['sha256']:raise ValueError('training/validation source changed')
        record=dict(format=FORMAT,dataset=ds,checkpoint_sha256=digest(src),environment_signature=cfg.signature(),environment_code=environment_hashes(),runtime_code=signature(),
            config=cfg.dict(),options=saved['options'],episode=saved['metadata']['episode'],validation_score=saved['metadata']['score'],contract=contract,
            inference='deterministic actor; no exploration or training updates',formal_test_not_yet_established=True)
        fp=folder/'freeze.json'
        if fp.exists():
            old=json.loads(fp.read_text(encoding='utf8'));old.pop('frozen_at_utc',None)
            if old!=record:raise ValueError('freeze record differs; use a separate version/output directory')
        elif not a.freeze:raise ValueError('not frozen: run with --freeze after choosing validation settings')
        dst=EC/'algorithms/asbd/model'/ds/'asbd.pt'
        if dst.exists() and digest(dst)!=digest(src):raise FileExistsError(str(dst)+' exists with different weights; back up explicitly')
        planned.append((src,dst,fp,record))
    for src,dst,fp,record in planned:
        if not fp.exists():write(fp,{**record,'frozen_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);shutil.copy2(fp,dst.with_name('freeze.json'))
        print('FROZEN AND EXPORTED '+str(dst),flush=True)
if __name__=='__main__':main()
