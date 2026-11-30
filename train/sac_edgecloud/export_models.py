from support import *
import argparse,shutil,datetime

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='train/outputs_sac')
    p.add_argument('--config',default='train/config.json')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--datasets',nargs='+',default=['eua_dataset','google_cluster_trace','alibaba_cluster_trace'])
    args=p.parse_args();cfg=runtime_config(args.config,args.seed)
    jobs=[]
    for dataset in args.datasets:
        source=Path(args.out)/('seed_%d'%args.seed)/dataset/'sac'
        report=json.loads((source/'summary.json').read_text(encoding='utf8'))
        if report['status']!='completed' or report['updates']<1:raise ValueError('Training incomplete: '+dataset)
        if report['checkpoint_sha256']!=pp.sha(source/'sac.pt'):raise ValueError('Checkpoint hash mismatch')
        if report['code']!=code_hashes():raise ValueError('Source changed after training; resolve before export')
        make_policy(cfg,source/'sac.pt',dataset,args.seed)
        target=ROOT/'benchmark/edge_cloud/algorithms/sac/model'/dataset
        jobs.append((dataset,source,target))
    for dataset,source,target in jobs:
        target.mkdir(parents=True,exist_ok=True)
        if (target/'sac.pt').exists():
            suffix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            shutil.copy2(target/'sac.pt',target/('sac.pt.before_'+suffix+'.bak'))
        temp=target/'sac.tmp';shutil.copy2(source/'sac.pt',temp);temp.replace(target/'sac.pt')
        shutil.copy2(source/'summary.json',target/'training_summary.json')
        shutil.copy2(source/'config.json',target/'training_config.json')
        if pp.sha(target/'sac.pt')!=pp.sha(source/'sac.pt'):raise RuntimeError('Copy verification failed')
        print('MODEL PASS',dataset,target/'sac.pt',flush=True)

if __name__=='__main__':main()
