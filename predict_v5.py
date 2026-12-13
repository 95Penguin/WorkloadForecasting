"""Replay one known fold with the frozen dual retrieval network."""
import argparse
import numpy as np
import torch
from experiments.retrieval_controls import replay
from experiments.retrieval import CONFIG, OUT
from utils.protocol import jobs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',default='MQPS')
    p.add_argument('--series',default=None)
    p.add_argument('--fold',type=int,default=1)
    p.add_argument('--seed',type=int,choices=CONFIG['seeds'],default=42)
    args=p.parse_args()
    torch.set_num_threads(1)
    for job in jobs('all'):
        s,i,_,day=job
        if s.dataset!=args.dataset or (args.series and s.name!=args.series) or i!=args.fold:
            continue
        err,d=replay(job,args.seed)
        if args.seed==42:
            with np.load(OUT/'predictions'/f'{s.dataset}_{s.name}_{i}_42.npz') as z:
                np.testing.assert_allclose(d['forecasts'],z['forecasts'],atol=1e-7)
        print(f'{s.dataset} {s.name} fold {i}, seed {args.seed}, {len(d["origin"])} windows')
        print(f'zMAE {err["dual"]:.6f}   MAE {err["dual"]*d["train_std"]:.4f}')
        print('First window, day lags 1 to 7, weights by retrieval head')
        print('Absolute',d['probabilities'][0,0].round(4))
        print('Change  ',d['probabilities'][0,1].round(4))
        print('lead_min    forecast         truth')
        for h,(a,b) in enumerate(zip(d['forecasts'][0],d['target'][0]),1):
            print(f'{h*1440//day:8} {a*d["train_std"]+d["train_mean"]:13.3f} {b*d["train_std"]+d["train_mean"]:13.3f}')
        return
    p.error('Unknown dataset, series or fold')


if __name__=='__main__':
    main()
