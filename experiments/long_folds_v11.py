"""Optional resume helper for the longest V11 folds. Never overwrite a published result."""
from train import CONFIG, CACHE, VERSION, run, jobs
import train
import os,numpy as np
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory


def worker(task):
    job,model,seed=task
    s,i,split,day=job
    prefix=f'{s.dataset}_{s.name}_{i}_{model}_{seed}'
    dest=CACHE/(prefix+'.npz')
    if dest.exists():
        with np.load(dest) as z:
            assert str(z['version'])==VERSION
        return prefix+' cached'
    with TemporaryDirectory(dir=CACHE) as tmp:
        from pathlib import Path
        train.CACHE=Path(tmp)
        try:
            run((job,model,seed,False))
            file=train.CACHE/dest.name
            with np.load(file) as z:
                assert str(z['version'])==VERSION and np.isfinite(z['pred']).all()
            try:
                os.link(file,dest)
            except FileExistsError:
                with np.load(file) as a,np.load(dest) as b:
                    np.testing.assert_allclose(a['pred'],b['pred'],rtol=1e-6)
        finally:
            train.CACHE=CACHE
    return prefix+' complete'


if __name__=='__main__':
    todo=[(job,m,seed) for job in reversed(list(jobs('core'))) if job[0].dataset=='Humas'
          for m in ('kae','patch') for seed in CONFIG['seeds']]
    with ProcessPoolExecutor(2) as pool:
        for item in pool.map(worker,todo):
            print(item,flush=True)
