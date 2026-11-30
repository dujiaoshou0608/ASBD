"""Plot CSV summaries after complete benchmark. Requires matplotlib, numpy."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from pathlib import Path
import argparse,csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.run_exp2 import ALGS,DATASETS,NAMES
LABELS=['FCFS','PSO','PSNET','GAT-MADRL','FDEdge','SAC','ASBD']
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/exp2');a=p.parse_args()
    out=Path(a.out);figs=out/'figures';figs.mkdir(exist_ok=True)
    stages=rows(out/'stage_summary.csv');win=rows(out/'windows.csv')
    # Each variable boundary-split window belongs to one of 60 base bins.
    acc=defaultdict(lambda:np.zeros(2))
    for r in win:
        left,right=float(r['start_normalized']),float(r['end_normalized'])
        b=min(59,int((left+right)*.5*60));key=(r['dataset'],r['algorithm'],r['scenario'],r['instance'],r['repeat'],b)
        acc[key]+=np.array([float(r['backlog_time_mean'])*(right-left),right-left])
    individual=defaultdict(list)
    for (ds,alg,mode,inst,rep,b),v in acc.items():individual[ds,alg,mode,inst,b].append(v[0]/v[1])
    mean=defaultdict(list)
    for (ds,alg,mode,inst,b),v in individual.items():mean[ds,alg,mode,b].append(float(np.mean(v)))
    for ds in DATASETS:
        fig,ax=plt.subplots(figsize=(11,5))
        for alg,label in zip(ALGS,LABELS):
            y=[np.mean(mean[ds,alg,'dynamic',b]) for b in range(60)]
            ax.plot((np.arange(60)+.5)/60,y,label=label,lw=2 if alg=='asbd' else 1.3)
        y=[np.mean(mean[ds,'asbd','normal',b]) for b in range(60)]
        ax.plot((np.arange(60)+.5)/60,y,'--',label='ASBD (no pressure)',color='black')
        for x in (.15,.30,.45,.60,.75):ax.axvline(x,color='grey',lw=.6,ls=':')
        ax.set(xlabel='Normalized arrival time t/T',ylabel='Window time-weighted mean backlog',title=ds)
        ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.15);fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(figs/(ds+'_windows.'+ext),dpi=200)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,5));x=np.arange(6);w=.105
        for k,(alg,label) in enumerate(zip(ALGS,LABELS)):
            rr=[next(r for r in stages if r['dataset']==ds and r['algorithm']==alg and r['scenario']=='dynamic' and r['stage']==name) for name in NAMES]
            y=np.array([float(r['mean']) for r in rr]);sd=np.array([float(r['sd']) for r in rr])
            ax.bar(x+(k-3)*w,y,w,label=label,yerr=sd,capsize=1)
        ax.set_xticks(x);ax.set_xticklabels(['S1: 0%','S2: 50%','S3: 70%','S4: 85%','S5: 50%','S6: 0%'])
        ax.set(ylabel='Stage time-weighted mean backlog',title=ds+' (mean ± instance SD)');ax.legend(ncol=4,fontsize=8)
        fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(figs/(ds+'_stages.'+ext),dpi=200)
        plt.close(fig)
    print('FIGURES:',figs.resolve())
if __name__=='__main__':main()
