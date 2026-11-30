"""Run with: python -m paper_reproduction.train (from its parent directory)."""
import argparse,csv,json,random,time
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .environment import UAVEnvironment,tensors
from .learner import Learner
from .networks import CooperativeActor

FORMAT='cmaddpg-paper-v1'

def evaluate(actor,c,device,episodes=5,seed=100000):
    env=UAVEnvironment(c,seed);totals=[]
    with torch.no_grad():
        for _ in range(episodes):
            obs=env.reset();total=0.
            for t in range(c.slots):
                action=actor(*tensors(obs,device))
                obs,_,_,info=env.step(action);total+=info['energy_j']
            totals.append(total/c.slots)
    return dict(mean_slot_energy_j=float(np.mean(totals)),episode_slot_energy_j=totals)


def save_actor(actor,c,path,episode,score):
    torch.save(dict(format=FORMAT,config=c.dict(),actor=actor.state_dict(),episode=episode,
                    validation=score,environment='paper-uav-id-not-common-simenv'),path)


def load_actor(path,device='cpu'):
    p=torch.load(path,map_location=device,weights_only=True)
    if p.get('format')!=FORMAT:raise ValueError('Not a C-MADDPG paper checkpoint. Legacy gat_madrl.pt is incompatible.')
    c=Config(**p['config']).validate();actor=CooperativeActor(c).to(device)
    actor.load_state_dict(p['actor'],strict=True);actor.eval()
    return actor,c


def main():
    p=argparse.ArgumentParser(description='Independent paper mechanism implementation, not common-simenv training')
    p.add_argument('--config');p.add_argument('--out',default='paper_runs/run1')
    p.add_argument('--episodes',type=int,default=1000)
    p.add_argument('--validate-every',type=int,default=20)
    p.add_argument('--validation-episodes',type=int,default=5)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.episodes,a.validate_every,a.validation_episodes)<1:p.error('Counts must be positive')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    c=Config(**(json.loads(Path(a.config).read_text()) if a.config else {})).validate()
    torch.set_num_threads(1);torch.manual_seed(c.seed);np.random.seed(c.seed);random.seed(c.seed)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    env=UAVEnvironment(c);learner=Learner(c,a.device);start=0;best=float('inf');updates=0
    protocol=dict(validate_every=a.validate_every,validation_episodes=a.validation_episodes)
    if a.resume:
        # Full resume contains RNG and replay objects. Only load your own trusted file.
        ck=torch.load(out/'resume.pt',map_location='cpu',weights_only=False)
        if ck['format']!=FORMAT or ck['config']!=c.dict() or ck['protocol']!=protocol:
            raise ValueError('Resume config/protocol mismatch')
        learner.load_state_dict(ck['learner']);start=ck['episode'];best=ck['best'];updates=ck['updates']
        env.rng.bit_generator.state=ck['env_rng'];np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
        if a.episodes<=start:p.error('--episodes must exceed completed episode count')
    elif any(out.iterdir()):p.error('Output directory is not empty; choose a new --out or --resume')
    (out/'config.json').write_text(json.dumps(c.dict(),indent=2))
    for ep in range(start+1,a.episodes+1):
        begin=time.perf_counter();obs=env.reset();total=0.;stats=None
        sigma=(c.noise_variance*c.noise_decay**ep)**.5
        for _ in range(c.slots):
            with torch.no_grad():action=learner.actor(*tensors(obs,a.device),noise_std=sigma)
            nxt,reward,done,info=env.step(action)
            learner.replay.add(obs,action['vector'][0].cpu().numpy(),reward,nxt,done)
            stats=learner.update()
            if stats is not None:updates+=1
            total+=info['energy_j'];obs=nxt
        val=None
        if ep%a.validate_every==0 or ep==a.episodes:
            val=evaluate(learner.actor,c,a.device,a.validation_episodes,c.seed+100000)
            if val['mean_slot_energy_j']<best:
                best=val['mean_slot_energy_j'];save_actor(learner.actor,c,out/'cmaddpg_best.pt',ep,val)
        row=dict(episode=ep,train_mean_slot_energy_j=total/c.slots,validation_mean_slot_energy_j=None if val is None else val['mean_slot_energy_j'],updates=updates,seconds=time.perf_counter()-begin,actor_loss=None if stats is None else stats['actor_loss'],critic_loss=None if stats is None else stats['critic_loss'])
        with (out/'history.csv').open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            if ep==1:w.writeheader()
            w.writerow(row)
        print(f"episode={ep}/{a.episodes} N={info['active_ids']} energy={total/c.slots:.6g} J updates={updates} seconds={row['seconds']:.2f}",flush=True)
        state=dict(format=FORMAT,config=c.dict(),protocol=protocol,learner=learner.state_dict(),episode=ep,best=best,updates=updates,env_rng=env.rng.bit_generator.state,numpy_rng=np.random.get_state(),python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else [])
        # Atomic episode checkpoint; includes replay for genuine continuation.
        torch.save(state,out/'resume.tmp');(out/'resume.tmp').replace(out/'resume.pt')
    (out/'summary.json').write_text(json.dumps(dict(status='completed',episodes=a.episodes,gradient_updates=updates,best_validation_mean_slot_energy_j=best,numerical_paper_reproduction_claimed=False),indent=2))
    if updates==0:print('WARNING: budget did not fill replay; no gradient update was performed.',flush=True)

if __name__=='__main__':main()
