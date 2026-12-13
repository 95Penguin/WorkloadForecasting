"""Small reproducible demonstration. No old prediction caches or Torch needed."""
import argparse
from pathlib import Path
import csv
import numpy as np
from utils.protocol import jobs
from utils.windows import make_windows
from utils.metrics import evaluate
from models.transfer import predict


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',default='MQPS',choices=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30'])
    parser.add_argument('--series',help='e.g. app0, MS0 or login_jul02')
    parser.add_argument('--fold',type=int,default=1)
    parser.add_argument('--output',type=Path,help='Optional new CSV for a rolling backtest')
    args=parser.parse_args()
    for s,fold,split,day in jobs('all'):
        if s.dataset!=args.dataset or (args.series and args.series!=s.name) or fold!=args.fold:
            continue
        w=make_windows(s.values,split,day)
        preds,weight=predict(w,day)
        z=preds['joint']
        row=next(evaluate(w,s,split,day)(z))
        print(f"{s.dataset} {s.name} fold {fold}, {len(z)} rolling windows")
        print(f"zMAE {row['z_mae']:.6f}   MAE {row['mae']:.4f}   RMSE {row['rmse']:.4f}")
        print("First 12 predictions in original units")
        print(np.round(z[0]*w.scale+w.mean,3))
        if args.output:
            with args.output.open('x',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(('origin_index','lead_minutes','actual','forecast','local_weight',
                                 'absolute_weight','aligned_weight'))
                for t,p,y,wt in zip(w.origins[w.test],z,w.target[w.test],weight):
                    for h,(pred,truth,mix) in enumerate(zip(p,y,wt),1):
                        writer.writerow((t,h*1440//day,truth*w.scale+w.mean,pred*w.scale+w.mean,*mix))
        return
    parser.error('Unknown series or fold for this dataset')


if __name__=='__main__':
    main()
