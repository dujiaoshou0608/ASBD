"""Verify completed training reports and native inference-loader compatibility.
Read-only: does not export/copy model weights or update experiment bindings.
"""
from __future__ import annotations
import argparse,sys
from pathlib import Path
from pressure_protocol import *
from pressure_backends import make_backend

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default=str(ROOT/'train/outputs_simple'))
    p.add_argument('--datasets',nargs='+',default=['eua_dataset','google_cluster_trace','alibaba_cluster_trace'])
    p.add_argument('--algorithms',nargs='+',choices=['psnet','gat_madrl'],default=['psnet','gat_madrl'])
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--config',default=str(ROOT/'train/config.json'))
    a=p.parse_args();cfg=Config.load(a.config,seed=a.seed);torch.set_num_threads(1)
    args=argparse.Namespace(device='cpu',replay_capacity=100)
    failed=[]
    for ds in a.datasets:
        for alg in a.algorithms:
            out=Path(a.source)/('seed_%d'%a.seed)/ds/alg
            try:
                summary=json.loads((out/'summary.json').read_text(encoding='utf8'))
                config=json.loads((out/'config.json').read_text(encoding='utf8'))
                if summary['status']!='completed' or summary['protocol']!=VERSION or summary['algorithm']!=alg or summary['dataset']!=ds:
                    raise ValueError('Not a completed matching pressure run')
                if not summary['checkpoint_replay_pass'] or not summary['all_size_scenario_pairs_seen']:
                    raise ValueError('Replay/coverage incomplete')
                if summary['warnings']:raise ValueError('Training warnings: '+str(summary['warnings']))
                if config['environment']!=cfg.dict():raise ValueError('Environment config changed')
                if config['code']!=code_signature(alg):raise ValueError('Code changed since training')
                backend=make_backend(alg,cfg,ds,args);path=out/backend.filename
                if sha(path)!=summary['checkpoint_sha256']:raise ValueError('Model hash mismatch')
                internal=backend.load_policy(path,a.seed+10000)
                if alg=='psnet':
                    from algorithms.psnet.online_adapter import TrainedPSNETPolicy
                    native=TrainedPSNETPolicy(cfg,path,seed=a.seed+10000)
                else:
                    from algorithms.gat_madrl.cloud_agent import load_policy
                    native=load_policy(cfg,path,dataset=ds)
                # Same tiny deterministic task stream and decode seed; validation data not needed.
                tasks=np.array([[.6,.1,.1,.6,float(i//3*3),4.] for i in range(12)],float)
                for sc in SCENARIOS:
                    # Construct fresh policies so state/RNG never leaks across episodes.
                    internal=backend.load_policy(path,a.seed+10000)
                    native=TrainedPSNETPolicy(cfg,path,seed=a.seed+10000) if alg=='psnet' else load_policy(cfg,path,dataset=ds)
                    r1=Monitor(tasks,cfg,scenario(tasks,cfg,sc)).run(internal)
                    r2=Monitor(tasks,cfg,scenario(tasks,cfg,sc)).run(native)
                    score(r1,cfg);score(r2,cfg)
                    keys=('target','dispatch','start','finish','status')
                    if [[r[k] for k in keys] for r in r1['tasks']] != [[r[k] for k in keys] for r in r2['tasks']]:
                        raise ValueError('Native inference semantics differ from training')
                print('MODEL PASS '+ds+'/'+alg,flush=True)
            except Exception as exc:
                failed.append(ds+'/'+alg);print('MODEL CHECK FAILED '+ds+'/'+alg+': '+str(exc),flush=True)
    if failed:raise SystemExit('Do not export yet. Failed: '+', '.join(failed))
    print('ALL MODELS PASS. Models remain in outputs_simple; experiment bindings have not been changed.')

if __name__=='__main__':main()
