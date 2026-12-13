"""V5. Fit only before the validation replay period, then freeze and score."""
import os
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from utils.protocol import ROOT,jobs
from utils.windows import make_windows
from models.transfer import historical,weights
from models.predictor import forecast
from models.ranked_retrieval import Ranker,candidates,train_one
from research.retrieval.probe import mix_mae

OUT=ROOT/'results/v5'
CONFIG=json.loads((ROOT/'configs/retrieval.json').read_text())
FILES=['configs/retrieval.json','models/ranked_retrieval.py','models/transfer.py',
       'models/predictor.py','models/calibration.py','utils/windows.py','models/historical_matching.py',
       'utils/datasets.py','utils/protocol.py','research/retrieval/probe.py','experiments/retrieval.py']
VERSION=hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in FILES)).hexdigest()


def score(w,day,base,t,y,refs,paths,valid,prob,cut,meta):
    f,a=refs
    u,v=weights(t,y,base,f,a,.5**(24/(day*CONFIG['half_hours'])))
    pred=base+u*(f-base)+v*(a-base)
    if not np.isfinite(pred).all():
        raise ValueError('Invalid prediction')
    e=pred[cut:]-y[cut:]
    err=np.abs(e)
    scale=w.scale
    out=dict(**meta,windows=len(err),z_mae=err.mean(),mae=scale*err.mean(),
             rmse=scale*np.sqrt(np.mean(e*e)),wape=100*scale*err.sum()/max(1e-9,np.abs(y[cut:]*scale+w.mean).sum()),
             local=np.abs(base[cut:]-y[cut:]).mean(),
             hurt=(err>np.abs(base[cut:]-y[cut:])+1e-8).mean(),
             near=err[:,:4].mean(),middle=err[:,4:8].mean(),far=err[:,8:].mean(),
             level_error=np.abs(f[cut:]-y[cut:]).mean(),change_error=np.abs(a[cut:]-y[cut:]).mean(),
             level_weight=u[cut:].mean(),change_weight=v[cut:].mean())
    if cut:
        frozen=base[cut:]+u[cut]*(f[cut:]-base[cut:])+v[cut]*(a[cut:]-base[cut:])
        out['frozen']=np.abs(frozen-y[cut:]).mean()
    if prob is not None:
        if not np.allclose(prob.sum(2),1.,atol=1e-6) or np.any(prob*(~valid[:,None,:])>1e-8):
            raise ValueError('Invalid retrieval probabilities')
        losses=np.abs(paths[cut:]-y[cut:,None,None,:]).mean(3)
        best=np.where(valid[cut:,None,:],losses,np.inf).min(2)
        winner=prob[cut:].argmax(2)
        regret=np.take_along_axis(losses,winner[...,None],2)[...,0]-best
        out.update(level_regret=regret[:,0].mean(),change_regret=regret[:,1].mean(),
                   disagree=(winner[:,0]!=winner[:,1]).mean())
    return out


def execute(task):
    (s,i,split,day),test,resume=task
    torch.set_num_threads(1)
    key=f'{s.dataset}_{s.name}_{i}'
    model_file=OUT/'checkpoints'/f'{key}.pt'
    dest=OUT/('test' if test else 'validation')/(key+'.csv')
    fingerprint=VERSION+hashlib.sha256(s.values[:split[1]*day].tobytes()).hexdigest()
    cached=None
    if (test or resume) and model_file.exists():
        cached=torch.load(model_file,map_location='cpu',weights_only=True)
        if cached['version']!=fingerprint:
            cached=None
    if not cached and test:
        raise ValueError('Missing or stale validation checkpoint: '+key)
    values=s.values.copy()
    if not test:
        values[split[1]*day:]=0.
    w=make_windows(values,split,day)
    n=int(w.train.sum())
    val=w.origins[w.validation]
    start=len(val)//2
    tune=w.validation & (w.origins+w.target.shape[1]<val[start])
    nv=int(tune.sum())
    replay=(w.validation & (w.origins>=val[start])) | (w.test & test)
    cut=len(val)-start if test else 0
    t=w.origins[replay]
    y=w.target[replay]
    if cut and t[cut-1]+y.shape[1]>=t[cut]:
        raise ValueError('Calibration and test overlap')
    base=forecast(w,tune,[w.history[:,-24:]])[0][start:start+len(t)]
    x,mask,path,scales=candidates(w,day)
    use=w.train|tune|replay
    xs=torch.tensor(x[use],dtype=torch.float32)
    ok=torch.tensor(mask[use])
    series=torch.tensor(path[use],dtype=torch.float32)
    label=torch.tensor(w.target[w.train|tune],dtype=torch.float32)
    raw=np.stack(historical(w,day,mode='raw'),axis=1)
    shape=np.stack(historical(w,day,mode='shape'),axis=1)
    src,dst=shape[w.train],raw[w.train]
    target=np.broadcast_to(w.target[w.train,None,:],src.shape)
    norm=np.maximum(((np.abs(src-target)+np.abs(dst-target))/2).mean((0,2)),1e-6)
    alpha=np.array([mix_mae(target[:,j],src[:,j],dst[:,j]) for j in (0,1)])
    shared=mix_mae(target,src,dst)
    records=[]
    models={}
    info=dict(dataset=s.dataset,series=s.name,fold=i)
    def record(name,seed,refs,prob=None,**extra):
        r=score(w,day,base,t,y,refs,path[replay],mask[replay],prob,cut,
                dict(**info,model=name,seed=seed))
        records.append({**r,**extra})
    for name,c in [('shape',0.),('raw',1.),('fixed',np.array([1.,0.])),
                   ('shared',shared),('separate',alpha)]:
        coeff=np.broadcast_to(c,(2,))[None,:,None]
        refs=(1-coeff)*shape[replay]+coeff*raw[replay]
        record(name,'fixed',refs.transpose(1,0,2))
    for name,(heads,coef) in CONFIG['models'].items():
        for seed in CONFIG['seeds']:
            label_key=f'{name}_{seed}'
            if cached:
                trained=cached['models'][label_key]
            else:
                trained=train_one((xs,ok),series,label,torch.tensor(norm,dtype=torch.float32),
                                  n,nv,heads,coef,seed,CONFIG['epochs'],CONFIG['patience'])
            state,epoch,trace=trained
            models[label_key]=trained
            net=Ranker(heads)
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                p=net(xs[n+nv:],ok[n+nv:]).exp().numpy()
            refs=np.einsum('ntd,ntdh->tnh',p,path[replay])
            record(name,seed,refs,p,best_epoch=epoch,epochs=len(trace),tune_loss=min(trace))
    if not cached:
        tmp=model_file.with_suffix('.tmp')
        torch.save(dict(version=fingerprint,models=models,scales=scales.tolist(),alpha=alpha.tolist()),tmp)
        tmp.replace(model_file)
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(records).to_csv(tmp,index=False)
    tmp.replace(dest)
    return key


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scope',choices=['pilot','core','all'],default='all')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--test',action='store_true',help='Read frozen checkpoints and replay existing test folds')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for folder in ['checkpoints','validation','test']:
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        tasks=[(j,args.test,args.resume) for j in jobs(args.scope)]
        for name in pool.map(execute,tasks):
            print(name,flush=True)
