"""Run counterfactual removals on frozen V5 heads without refitting the network."""
import os
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import hashlib
import numpy as np
import pandas as pd
import torch
from experiments.retrieval import VERSION, CONFIG, OUT
from models.ranked_retrieval import Ranker,candidates
from models.transfer import weights
from models.selection import combine
from models.predictor import forecast
from utils.windows import make_windows
from utils.protocol import jobs


def replay(job,seed=42,prepared=None):
    s,i,split,day=job
    w,base,data,cp,cut,keep=prepared or prepare(job)
    x,mask,paths=data
    state=cp['models'][f'dual_{seed}'][0]
    net=Ranker(2)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        p=net(torch.tensor(x,dtype=torch.float32),torch.tensor(mask)).exp().numpy()
    y=w.target[keep]
    t=w.origins[keep]
    decay=.5**(24/(day*CONFIG['half_hours']))
    def mix(probs):
        f,g=np.einsum('ntd,ntdh->tnh',probs,paths)
        a,b=weights(t,y,base,f,g,decay)
        return base+a*(f-base)+b*(g-base),f,g,a,b

    joint,f,g,a,b=mix(p)
    preds=dict(dual=joint,swap=mix(p[:,::-1])[0],tied=mix(np.repeat(p.mean(1,keepdims=True),2,axis=1))[0],
               no_change=combine(t,y,base,f,day),no_level=combine(t,y,base,g,day),
               no_local=combine(t,y,f,g,day),local=base,
               frozen=base+a[cut]*(f-base)+b[cut]*(g-base))
    row={k:np.abs(v[cut:]-y[cut:]).mean() for k,v in preds.items()}
    # Full head distributions and per-step calibration can be inspected independently.
    return row,dict(origin=t[cut:],forecasts=joint[cut:],target=y[cut:],local=base[cut:],
                    level=f[cut:],change=g[cut:],level_gain=a[cut:],change_gain=b[cut:],
                    probabilities=p[cut:],train_mean=w.mean,train_std=w.scale)


def prepare(job):
    s,i,split,day=job
    key=f'{s.dataset}_{s.name}_{i}'
    cp=torch.load(OUT/'checkpoints'/f'{key}.pt',weights_only=True,map_location='cpu')
    assert cp['version']==VERSION+hashlib.sha256(s.values[:split[1]*day].tobytes()).hexdigest()
    w=make_windows(s.values,split,day)
    val=w.origins[w.validation]
    boundary=val[len(val)//2]
    tune=w.validation & (w.origins+w.target.shape[1]<boundary)
    base=forecast(w,tune,[w.history[:,-24:]])[0][len(val)//2:]
    keep=(w.validation|w.test) & (w.origins>=boundary)
    x,valid,paths,scale=candidates(w,day)
    np.testing.assert_allclose(scale,cp['scales'])
    return w,base,(x[keep],valid[keep],paths[keep]),cp,len(val)-len(val)//2,keep


def main():
    torch.set_num_threads(1)
    out=OUT/'predictions'
    out.mkdir(exist_ok=True)
    rows=[]
    for job in jobs('all'):
        s,i,_,_=job
        prepared=prepare(job)
        for seed in CONFIG['seeds']:
            err,values=replay(job,seed,prepared)
            rows.append(dict(dataset=s.dataset,series=s.name,fold=i,seed=seed,**err))
            if seed==42:
                np.savez_compressed(out/f'{s.dataset}_{s.name}_{i}_42.npz',**values)
    keys=['dataset','series','fold','seed']
    result=pd.DataFrame(rows)
    check=pd.read_csv(OUT/'test_runs.csv').query("model=='dual'").copy()
    check['seed']=check.seed.astype(int)
    np.testing.assert_allclose(result.set_index(keys).sort_index()[['dual','frozen']],
                               check.set_index(keys).sort_index()[['z_mae','frozen']],rtol=1e-6)
    result.to_csv(OUT/'controls.csv',index=False)
    folds=result.groupby(keys[:3]).mean(numeric_only=True).drop(columns='seed')
    pairs=[]
    for ds,group in folds.groupby(level=0):
        for k in group.columns.drop('dual'):
            pairs.append(dict(dataset=ds,comparison=k,dual=group.dual.mean(),baseline=group[k].mean(),
                         gain=100*(1-group.dual.mean()/group[k].mean()),
                         median=(100*(1-group.dual/group[k])).median(),
                         wins=(group.dual<group[k]).sum(),folds=len(group)))
    summary=pd.DataFrame(pairs)
    print(summary.pivot(index='comparison',columns='dataset',values='gain').round(3))
    summary.to_csv(OUT/'controls_summary.csv',index=False)


if __name__=='__main__':
    main()
