"""Follow-up study. Replay the same correction with just one reference at a time."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from utils.windows import make_windows
from utils.protocol import OUT, jobs
from models.selection import combine, select
from models.historical_matching import retrieve
from models.predictor import forecast


def run(job):
    s,fold,split,day = job
    key=f'{s.dataset}_{s.name}_{fold}'
    w=make_windows(s.values,split,day)
    held=w.validation|w.test
    n=int(w.validation.sum())
    start=n//2
    cut=n-start
    times=w.origins[held][start:]
    actual=w.target[held][start:]
    tune=w.validation & (w.origins+actual.shape[1] < times[0])
    local=w.history[:,-24:]
    context=[local,w.prefixes.reshape(len(local),-1),w.paths.reshape(len(local),-1)]
    def fit(features):
        return forecast(w,tune,features)[0][start:]
    b=fit([local])
    same=w.paths[held][start:]
    level=w.recent[held][start:,:3].mean(1)[:,None]
    shift=(same-w.levels[held][start:,:,None]).mean(1)
    change=retrieve(w,day)[0]
    refs=dict(yesterday=same[:,0],mean3=same.mean(1),delta3=level+shift,
              matched=fit(context+[change]))
    choice, scores=select(times,actual,b,refs,cut,day)
    # Extra ablations are diagnostic only. They cannot enter the selection.
    refs.update(context=fit(context),direct=level+change[held][start:])
    for name,days,mode in [('uniform',7,'equal'),('three',3,'shape'),('raw',7,'raw')]:
        refs[name]=fit(context+[retrieve(w,day,days,mode)[0]])
    preds={name:combine(times,actual,b,p,day)[cut:] for name,p in refs.items()}
    with np.load(OUT/'compact'/(key+'.npz')) as saved:
        np.testing.assert_allclose(saved['feedback'],preds['matched'],atol=1e-8)
        np.testing.assert_array_equal(saved['origins'],times[cut:])
    preds['selected']=preds[choice]
    path=OUT/'references'/(key+'.npz')
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,origins=times[cut:],names=list(preds),choice=choice,
                        options=list(scores),scores=list(scores.values()),**preds)
    tmp.replace(path)
    return key+' '+choice


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    (OUT/'references').mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for status in pool.map(run,jobs('all')):
            print(status,flush=True)
