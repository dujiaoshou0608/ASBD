import argparse,json
from .train import load_actor,evaluate

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--episodes',type=int,default=100);p.add_argument('--seed',type=int,default=200000)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    if a.episodes<1:p.error('--episodes must be positive')
    actor,c=load_actor(a.checkpoint,a.device)
    print(json.dumps(evaluate(actor,c,a.device,a.episodes,a.seed),indent=2))
if __name__=='__main__':main()
