"""Matched experiments on the same chronological folds as V5."""
import os
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[env]='1'
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from experiments.retrieval import VERSION as PARENT,score
from models.ranked_retrieval import Ranker,candidates,train_one
from models.transfer import historical
from models.predictor import forecast
from utils.protocol import ROOT,jobs
from utils.windows import make_windows

OUT=ROOT/'results/v6'
CFG=json.loads((ROOT/'configs/v6.json').read_text())
FEATURES=['raw','shape','level','slope','diff']


def digest(group,series,split,day):
    sources=['configs/v6.json','experiments/encode_v6.py']
    if group!='ablate':
        sources.append('models/siamese_v6.py')
    h=hashlib.sha256(PARENT.encode())
    for filename in sources:
        h.update((ROOT/filename).read_bytes())
    h.update(str((split,day)).encode())
    h.update(series.values[:split[1]*day].tobytes())
    return h.hexdigest()


def fit_score(task):
    (s,i,split,day),group,stage,resume=task
    torch.set_num_threads(1)
    key=f'{s.dataset}_{s.name}_{i}'
    test=stage=='test'
    folder=OUT/group
    dest=folder/stage/(key+'.csv')
    file=folder/'checkpoints'/(key+'.pt')
    version=digest(group,s,split,day)
    saved=None
    if (test or resume) and file.exists():
        item=torch.load(file,map_location='cpu',weights_only=True)
        if item['version']==version:
            saved=item['models']
    if test and saved is None:
        raise ValueError('Missing or stale checkpoint: '+key)
    values=s.values.copy()
    if not test:
        values[split[1]*day:]=0.
    w=make_windows(values,split,day)
    val=w.origins[w.validation]
    start=len(val)//2
    tune=w.validation & (w.origins+w.target.shape[1]<val[start])
    n,nv=int(w.train.sum()),int(tune.sum())
    replay=(w.validation & (w.origins>=val[start])) | (w.test & test)
    cut=len(val)-start if test else 0
    t,y=w.origins[replay],w.target[replay]
    if cut and t[cut-1]+y.shape[1]>=t[cut]:
        raise ValueError('Calibration and test overlap')
    base=forecast(w,tune,[w.history[:,-24:]])[0][start:start+len(t)]
    x,mask,path,_=candidates(w,day)
    use=w.train|tune|replay
    xs=torch.tensor(x[use],dtype=torch.float32)
    ok=torch.tensor(mask[use])
    series=torch.tensor(path[use],dtype=torch.float32)
    label=torch.tensor(w.target[w.train|tune],dtype=torch.float32)
    ref_error=[]
    for mode in ('raw','shape'):
        ref=np.stack(historical(w,day,mode=mode),axis=1)
        ref_error.append(np.abs(ref[w.train]-w.target[w.train,None,:]).mean((0,2)))
    norm=torch.tensor(np.maximum(np.mean(ref_error,0),1e-6),dtype=torch.float32)
    raw=None
    aux=None
    if group!='ablate':
        from models.siamese_v6 import make_input, build, fit, gain_proxy
        raw=make_input(w,day,use)
        if group=='gain' and saved is None:
            aux=gain_proxy(w,day)
    records=[]
    states={}
    for name in CFG[group]:
        features=xs
        if name.startswith('drop_'):
            features=xs.clone()
            features[:,:,FEATURES.index(name[5:])]=0
        for seed in CFG['seeds']:
            tag=f'{name}_{seed}'
            if saved is not None:
                result=saved[tag]
            else:
                tic=perf_counter()
                if group=='ablate':
                    result=train_one((features,ok),series,label,norm,n,nv,2,0.,seed,
                                     CFG['epochs'],CFG['patience'])
                else:
                    result=fit(name,raw,xs,ok,series,label,norm,n,nv,seed,CFG,aux)
                result=(*result,perf_counter()-tic)
            states[tag]=result
            state,chosen,trace,seconds=result
            net=Ranker(2) if group=='ablate' else build(name)
            net.load_state_dict(state)
            net.eval()
            j=slice(n+nv,None)
            with torch.no_grad():
                prob=(net(features[j],ok[j]) if group=='ablate' or name=='baseline_gain'
                      else net(raw[j],features[j],ok[j])).exp().numpy()
            refs=np.einsum('ntd,ntdh->tnh',prob,path[replay])
            info=dict(dataset=s.dataset,series=s.name,fold=i,model=name,seed=seed,
                      best_epoch=chosen,epochs=len(trace),seconds=seconds,
                      params=sum(p.numel() for p in net.parameters()))
            records.append(score(w,day,base,t,y,refs,path[replay],mask[replay],prob,cut,info))
    if saved is None:
        tmp=file.with_suffix('.tmp')
        torch.save(dict(version=version,models=states),tmp)
        tmp.replace(file)
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(records).to_csv(tmp,index=False)
    tmp.replace(dest)
    return key


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=['ablate','cnn','gain'])
    parser.add_argument('--stage',choices=['validation','test'],default='validation')
    parser.add_argument('--scope',choices=['pilot','core','all'],default='all')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for d in ['checkpoints',args.stage]:
        (OUT/args.group/d).mkdir(parents=True,exist_ok=True)
    tasks=[(job,args.group,args.stage,args.resume) for job in jobs(args.scope)]
    with ProcessPoolExecutor(args.workers) as pool:
        for key in pool.map(fit_score,tasks):
            print(key,flush=True)
