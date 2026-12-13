"""Benchmark a fresh V5 fit and checkpoint replay in an isolated temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from experiments import retrieval as v5
from experiments import retrieval_controls as controls
from utils.protocol import jobs
from utils.windows import make_windows
import numpy as np
import torch


def main():
    torch.set_num_threads(1)
    # No process startup or data file reads in the timings below.
    for job in jobs('pilot'):
        s,fold,split,day=job
        w=make_windows(s.values,split,day)
        key=f'{s.dataset}_{s.name}_{fold}'
        with TemporaryDirectory() as tmp, patch.object(v5,'OUT',Path(tmp)), patch.object(controls,'OUT',Path(tmp)):
            for d in ['checkpoints','validation']:
                (Path(tmp)/d).mkdir()
            start=perf_counter()
            v5.execute((job,False,False))
            train=perf_counter()-start
            times=[]
            for _ in range(3):
                start=perf_counter()
                errors,_=controls.replay(job,42)
                times.append(perf_counter()-start)
            saved=torch.load(Path(tmp)/'checkpoints'/f'{key}.pt',weights_only=True)
            runs=saved['models']
            print(key,'training_windows',int(w.train.sum()),'test_windows',int(w.test.sum()),
                  'models',len(runs),'epochs',sum(len(r[2]) for r in runs.values()),
                  'fit_validate_seconds',round(train,3),'replay_median_seconds',round(np.median(times),3),
                  'dual_zMAE',round(errors['dual'],6),flush=True)


if __name__=='__main__':
    main()
