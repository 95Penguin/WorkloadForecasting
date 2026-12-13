"""Isolate feedback by replaying the existing V5 dual ranker."""
from concurrent.futures import ProcessPoolExecutor
from experiments.retrieval_controls import prepare
from experiments.retrieval import CONFIG,ROOT,jobs
from models.ranked_retrieval import Ranker
from models.memory_v7 import compare
import torch
import numpy as np
import pandas as pd

OUT=ROOT/'results/v7'


def run(job):
    torch.set_num_threads(1)
    s,i,split,day=job
    w,b,(x,mask,paths),cp,cut,keep=prepare(job)
    y=w.target[keep]
    t=w.origins[keep]
    rows=[]
    for seed in CONFIG['seeds']:
        net=Ranker(2)
        net.load_state_dict(cp['models'][f'dual_{seed}'][0])
        net.eval()
        with torch.no_grad():
            p=net(torch.tensor(x,dtype=torch.float32),torch.tensor(mask)).exp().numpy()
        f,a=np.einsum('ntd,ntdh->tnh',p,paths)
        predictions,best,eta,c=compare(t,y,b,f,a,day,cut)
        for method,pred in predictions.items():
            diff=pred-y[cut:]
            if not np.isfinite(diff).all():
                raise ValueError('Non-finite forecast')
            rows.append(dict(dataset=s.dataset,series=s.name,fold=i,seed=seed,method=method,
                             windows=len(pred),z_mae=np.abs(diff).mean(),mae=np.abs(diff).mean()*w.scale,
                             rmse=np.sqrt(np.mean(diff**2))*w.scale,chosen=best,eta=eta,
                             intercept=c[0],bias=c[1],surge=c[2],advantage=c[3]))
    return rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for batch in pool.map(run,jobs('all')):
            rows.extend(batch)
            print(batch[0]['dataset'],batch[0]['series'],batch[0]['fold'],flush=True)
    data=pd.DataFrame(rows)
    key=['dataset','series','fold','seed']
    old=pd.read_csv(ROOT/'results/v5/test_runs.csv').query("model=='dual'").copy()
    old.seed=old.seed.astype(int)
    new=data[data.method=='h6'].set_index(key).sort_index()
    old=old.set_index(key).sort_index()
    assert new.index.equals(old.index)
    np.testing.assert_allclose(new.z_mae,old.z_mae,rtol=1e-6)
    data.to_csv(OUT/'runs.csv',index=False)
    folds=data.groupby(key[:3]+['method']).z_mae.mean().unstack()
    folds.to_csv(OUT/'folds.csv')
    results=[]
    for ds,g in folds.groupby(level=0):
        for col in g.columns:
            results.append(dict(dataset=ds,method=col,z_mae=g[col].mean(),folds=len(g),
                                gain_6=100*(1-g[col].mean()/g.h6.mean()),wins_6=(g[col]<g.h6).sum(),
                                gain_tuned=100*(1-g[col].mean()/g.tuned.mean()),wins_tuned=(g[col]<g.tuned).sum()))
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary.pivot(index='method',columns='dataset',values='gain_6').round(3))
