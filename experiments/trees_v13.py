"""Use unchanged V4 training, with per-fold resume and a separate cache."""
from experiments.holdout_v13 import OUT,cohort,key,jobs
from experiments import tree
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import os,sys

def run(job):
    tree.OUT=OUT
    k=key(job)
    f=OUT/'tree'/(k+'.npz')
    if f.exists():
        return k+' saved'
    start=perf_counter()
    tree.run(job)
    return f'{k} {perf_counter()-start:.2f}s'


if __name__=='__main__':
    os.environ['MPLCONFIGDIR']=str(OUT.parent.parent/'.cache/mpl')
    if sys.platform=='darwin':
        import torch
        from pathlib import Path
        os.environ['DYLD_LIBRARY_PATH']=str(Path(torch.__file__).resolve().parent/'lib')
    (OUT/'tree').mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for j,k in enumerate(pool.map(run,[job for job in jobs('all') if job[3]==48]+list(cohort())),1):
            print(j,k,flush=True)
