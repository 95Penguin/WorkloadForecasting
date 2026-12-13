"""Replay one development fold with V5 retrieval and the fixed V9 correction."""
import argparse
from experiments.horizon_v8 import load_job, probs, CONFIG, jobs, torch, np
from models.consistency import combine


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',default='MQPS')
    p.add_argument('--series')
    p.add_argument('--fold',type=int,default=1)
    p.add_argument('--seed',type=int,choices=CONFIG['seeds'],default=42)
    p.add_argument('--cold',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    for job in jobs('all'):
        s,i,_,day=job
        if s.dataset!=args.dataset or (args.series and args.series!=s.name) or i!=args.fold:
            continue
        w,b,x,valid,paths,cp,cut,t,y=load_job(job,True)
        prob,_=probs('dual',cp['models'][f'dual_{args.seed}'][0],x,valid)
        start=cut if args.cold else 0
        pred,mass=combine(t[start:],y[start:],b[start:],paths[start:],prob[start:,:,:,0],day)
        pred,mass=pred[cut-start:],mass[cut-start:]
        zmae=np.abs(pred-y[cut:]).mean()
        print(f'{s.dataset} {s.name} fold {i} seed {args.seed} windows {len(pred)}')
        print(f'zMAE {zmae:.7f}  MAE {zmae*w.scale:.5g}')
        print('First origin, weights and forecast in original units')
        print('minutes   local   level  change     forecast       actual')
        for h, (r,a,m) in enumerate(zip(pred[0],y[cut],mass[0]),1):
            print(f'{1440*h//day:7} {m[0]:7.3f} {m[1]:7.3f} {m[2]:7.3f} '
                  f'{r*w.scale+w.mean:12.5g} {a*w.scale+w.mean:12.5g}')
        return
    p.error('Unknown dataset, series or fold')


if __name__=='__main__':
    main()
