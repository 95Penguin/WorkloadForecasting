"""Mechanism check on validation only. Run from project root via python -m research.retrieval.probe."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from utils.windows import make_windows
from utils.protocol import jobs
from models.transfer import historical, weights
from models.predictor import forecast


def mix_mae(y, a, b):
    """Exact one-dimensional convex fit of a + alpha*(b-a) under L1 error."""
    d=b-a
    keep=np.abs(d)>1e-10
    if not keep.any():
        return .5
    v=(y-a)[keep]/d[keep]
    wt=np.abs(d[keep])
    order=v.argsort()
    pos=np.searchsorted(wt[order].cumsum(),wt.sum()/2)
    return np.clip(v[order[pos]],0,1)


def study(s,i,split,day):
    # Exclude test values before passing data to the existing window builder.
    x=s.values.copy()
    x[split[1]*day:]=0.
    w=make_windows(x,split,day)
    mask=w.validation
    ts=w.origins[mask]
    start=len(ts)//2
    tuning=mask & (w.origins+w.target.shape[1]<ts[start])
    baseline,_=forecast(w,tuning,[w.history[:,-24:]])
    base=baseline[start:len(ts)]
    t=ts[start:]
    truth=w.target[mask][start:]
    raw=historical(w,day,mode='raw')
    shape=historical(w,day,mode='shape')
    y=w.target[w.train]
    src=np.stack([v[w.train] for v in shape])
    dst=np.stack([v[w.train] for v in raw])
    shared=mix_mae(np.stack([y,y]),src,dst)
    # Shared control with equal relative importance for the two uses.
    # Normalize by mean training error averaged over the two endpoint rules.
    scale=(np.abs(src-y)+np.abs(dst-y)).mean((1,2),keepdims=True)/2
    scale=np.maximum(scale,1e-10)
    balanced=mix_mae(y/scale,src/scale,dst/scale)
    a,b=[mix_mae(y,m,n) for m,n in zip(src,dst)]
    out=dict(dataset=s.dataset,series=s.name,fold=i,n=len(t),raw_share=shared,
             abs_raw_share=a,change_raw_share=b)
    def mae(pred):
        return np.abs(pred-truth).mean()
    def ref(k,alpha):
        return ((1-alpha)*shape[k]+alpha*raw[k])[mask][start:]
    out.update(abs_shape=mae(ref(0,0)),abs_raw=mae(ref(0,1)),
               change_shape=mae(ref(1,0)),change_raw=mae(ref(1,1)))
    for name,p,q in [('v4',0,0),('raw',1,1),('by_use',1,0),('reverse',0,1),
                     ('fit_shared',shared,shared),('balanced',balanced,balanced),('fit_separate',a,b)]:
        f,g=ref(0,p),ref(1,q)
        u,v=weights(t,truth,base,f,g,.5**(4/day))
        out[name]=mae(base+u*(f-base)+v*(g-base))
    return out


if __name__=='__main__':
    dest=Path(__file__).resolve().parent
    data=pd.DataFrame([study(*job) for job in jobs('all')])
    data.to_csv(dest/'folds.csv',index=False)
    rows=[]
    for name,part in data.groupby('dataset',sort=False):
        line=dict(dataset=name,folds=len(part),windows=part.n.sum())
        for k in ['abs_shape','abs_raw','change_shape','change_raw','v4','raw','by_use',
                  'reverse','fit_shared','balanced','fit_separate','abs_raw_share','change_raw_share']:
            line[k]=part[k].mean()
        for a,b in [('abs_raw','abs_shape'),('change_shape','change_raw'),('by_use','v4'),
                    ('by_use','raw'),('fit_separate','fit_shared'),('fit_separate','balanced'),('fit_separate','raw'),('fit_separate','v4')]:
            line[a+'_vs_'+b]=100*(1-part[a].mean()/part[b].mean())
            line[a+'_wins_vs_'+b]=(part[a]<part[b]).sum()
        rows.append(line)
    summary=pd.DataFrame(rows).set_index('dataset')
    summary.to_csv(dest/'summary.csv')
    print(summary.T.round(5).to_string())
