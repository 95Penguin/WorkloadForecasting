"""Direct seven-day LightGBM control with chronological validation."""
import os
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from utils.windows import make_windows
from utils.protocol import OUT, jobs


def features(w,day):
    # Same observation budget as transfer.py, including current and seven daily prefixes.
    t = w.origins
    end = t[:,None]-day*np.arange(1,8)
    valid = end>=7
    prev = w.filled[np.maximum(end[...,None]-np.arange(8),0)]
    prev[~valid] = np.nan
    level = prev[...,:3].mean(2)
    paths = w.filled[np.maximum(end[...,None]+np.arange(1,13),0)]
    paths[~valid] = np.nan
    anchor = w.recent[:,:3].mean(1)
    phase = 2*np.pi*t/day
    common = np.column_stack((anchor,w.history[:,-24:]-anchor[:,None],np.diff(w.recent),
                              np.sin(phase),np.cos(phase),level-anchor[:,None],
                              (prev-level[...,None]).reshape(len(t),-1)))
    for h in range(paths.shape[2]):
        change = paths[:,:,h]-level
        yield np.column_stack((common,paths[:,:,h],change,np.nanmean(change,1),
                               np.nanstd(change,1))),anchor


def run(job):
    import lightgbm as lgb
    s,i,split,day=job
    key=f'{s.dataset}_{s.name}_{i}'
    w=make_windows(s.values,split,day)
    predictions=[]
    logs=[]
    for h,(x,anchor) in enumerate(features(w,day)):
        target=w.target[:,h]-anchor
        models=[]
        for leaves in (7, 15):
            train=lgb.Dataset(x[w.train],label=target[w.train])
            val=lgb.Dataset(x[w.validation],label=target[w.validation],reference=train)
            model=lgb.train(dict(objective='regression',metric='l1',learning_rate=.07,
                        num_leaves=leaves,min_data_in_leaf=18,max_bin=63,num_threads=1,
                        deterministic=True,force_col_wise=True,seed=42,verbosity=-1),
                        train,num_boost_round=200,valid_sets=[val],valid_names=['val'],
                        callbacks=[lgb.early_stopping(18,verbose=False)])
            models.append(model)
        losses=[m.best_score['val']['l1'] for m in models]
        j=int(np.argmin(losses))
        logs.append([j,*losses,*(m.best_iteration for m in models)])
        predictions.append(models[j].predict(x[w.test],num_threads=1)+anchor[w.test])
    path=OUT/'tree'/(key+'.npz')
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,origins=w.origins[w.test],pred=np.stack(predictions,1),log=logs)
    tmp.replace(path)
    return key


if __name__=='__main__':
    if sys.platform=='darwin':
        import torch
        runtime=Path(torch.__file__).resolve().parent/'lib'
        if (runtime/'libomp.dylib').exists():
            os.environ['DYLD_LIBRARY_PATH']=str(runtime)+os.pathsep+os.environ.get('DYLD_LIBRARY_PATH','')
    (OUT/'tree').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        for result in pool.map(run,jobs('core')):
            print(result,flush=True)
