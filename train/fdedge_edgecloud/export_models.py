from pathlib import Path
import argparse,json,hashlib,shutil,datetime
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--out',default='train/outputs_fdedge');p.add_argument('--seed',type=int,default=2026)
p.add_argument('--datasets',nargs='+',default=['eua_dataset','google_cluster_trace','alibaba_cluster_trace']);a=p.parse_args()
items=[]
for ds in a.datasets:
    src=ROOT/a.out/('seed_'+str(a.seed))/ds/'fdedge';summary=json.loads((src/'summary.json').read_text())
    if summary['status']!='completed' or hashlib.sha256((src/'fdedge.pt').read_bytes()).hexdigest()!=summary['checkpoint_sha256']:raise RuntimeError('Unverified checkpoint '+ds)
    dst=ROOT/'benchmark/edge_cloud/algorithms/fdedge/model'/ds;items.append((src,dst))
for src,dst in items:
    dst.mkdir(parents=True,exist_ok=True)
    if (dst/'fdedge.pt').exists():shutil.copy2(dst/'fdedge.pt',dst/('fdedge.'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.bak'))
    for name in ['fdedge.pt','summary.json','config.json']:shutil.copy2(src/name,dst/name)
    assert hashlib.sha256((src/'fdedge.pt').read_bytes()).digest()==hashlib.sha256((dst/'fdedge.pt').read_bytes()).digest()
    print('COPIED',dst/'fdedge.pt')
