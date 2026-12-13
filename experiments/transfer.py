"""Exploratory follow-up to the paired reference study."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
from models.transfer import predict
from utils.protocol import jobs, OUT
from utils.windows import make_windows


def run(job):
    s,i,split,day=job
    key=f'{s.dataset}_{s.name}_{i}'
    w=make_windows(s.values,split,day)
    start=perf_counter()
    preds,weights=predict(w,day,controls=True)
    elapsed=perf_counter()-start
    assert np.isfinite(weights).all() and weights.min()>=-1e-10
    with np.load(OUT/'references'/(key+'.npz')) as z:
        np.testing.assert_array_equal(z['origins'],w.origins[w.test])
        np.testing.assert_allclose(z['direct'],preds['aligned'],atol=1e-8)
    file=OUT/'transfer'/(key+'.npz')
    tmp=file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,origins=w.origins[w.test],names=list(preds),weights=weights,**preds)
    tmp.replace(file)
    return f'{key} {elapsed:.3f}s'


if __name__=='__main__':
    (OUT/'transfer').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        for result in pool.map(run,jobs('all')):
            print(result,flush=True)
