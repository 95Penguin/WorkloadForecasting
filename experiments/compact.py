"""Run all predeclared controls on existing folds, without changing v1-v3."""
import os
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
import argparse
from time import perf_counter
import numpy as np
from models.model import run
from utils.protocol import OUT, jobs
from utils.windows import make_windows


def evaluate(job):
    s,i,split,day = job
    key = f'{s.dataset}_{s.name}_{i}'
    w = make_windows(s.values,split,day)
    start = perf_counter()
    preds,stats = run(w,day,ablate=True)
    assert all(a.shape==w.target[w.test].shape and np.isfinite(a).all() for a in preds.values())
    path = OUT/'compact'/(key+'.npz')
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**preds,**stats,origins=w.origins[w.test],names=list(preds))
    tmp.replace(path)
    return f'{key} {perf_counter()-start:.2f}s'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scope',choices=['pilot','core','all'],default='all')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    (OUT/'compact').mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for status in pool.map(evaluate,jobs(args.scope)):
            print(status,flush=True)
