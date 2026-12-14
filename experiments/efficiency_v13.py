"""Matched CPU efficiency pilot. One worker process per model and seed-42 MQPS app0 fold 1."""
from experiments.holdout_v13 import ROOT,OUT,jobs,np
from time import perf_counter
import json, sys, resource, os
from multiprocessing import get_context
import torch,pandas as pd
import train
from experiments.horizon_v8 import training
from models.ranked_retrieval import train_one,Ranker,candidates
from models.predictor import forecast
from models.consistency import combine
from utils.windows import make_windows,robust_ridge
from models.audit_v10 import bank
from experiments import saraf_v13 as sf

def bench(name):
    torch.set_num_threads(1)
    s,i,split,day=next(jobs('pilot'))
    w=make_windows(s.values,split,day)
    n,nv=int(w.train.sum()),int(w.validation.sum())
    L=n+nv
    y=torch.tensor(w.target[w.train|w.validation],dtype=torch.float32)
    t=w.origins[w.test]
    N=len(t)
    seed=42
    tag='MQPS_app0_1'
    t0=perf_counter()
    if name=='v9':
        vt=w.origins[w.validation]
        tune=w.validation&(w.origins+12<vt[nv//2])
        _,regs=forecast(w,tune,[w.history[:,-24:]])
        data=np.column_stack([np.ones(n),w.history[w.train,-24:]])
        beta=np.column_stack([robust_ridge(data,col,reg) for col,reg in zip(w.target[w.train].T,regs)])
        xx,m,pp,target,norm,_=training(w,day)
        state,epoch,trace=train_one((xx,m),pp,target,norm,n,len(xx)-n,2,0.,seed,32,6)
        net=Ranker(2)
        net.load_state_dict(state)
        scales=candidates(w,day)[-1]
        epochs=len(trace)
        def prepare():
            _,_,fx,ok,paths=bank(w.filled,t,day,scales)
            local=np.column_stack([np.ones(N),w.history[w.test,-24:]])@beta
            return local,torch.tensor(fx,dtype=torch.float32),torch.tensor(ok),paths
        def infer(inputs):
            local,fx,ok,paths=inputs
            p=torch.cat([net(a,b).exp() for a,b in zip(fx.split(256),ok.split(256))]).numpy()
            return combine(t,w.target[w.test],local,paths,p,day)[0]
        with np.load(OUT/'main'/(tag+'.npz')) as z:
            expected=z['v9_cold_42']
    elif name=='saraf':
        with np.load(OUT/'saraf'/(tag+'.npz')) as z:
            length=int(z['length42'])
            expected=z['42']
        k=10 if length==day//2 else 20
        features=sf.prepare(s,w,day,length,k)
        # Capture the fitted upstream net for a repeatable inference-only measurement.
        from unittest.mock import patch
        saved=[]
        factory=sf.network
        def record(*args):
            obj=factory(*args)
            saved.append(obj)
            return obj
        with patch.object(sf,'network',record):
            _,_,_,epochs,_=sf.fit(features,day,k,seed,n,nv,y)
        net=saved[0]
        def prepare():
            return features[0],torch.arange(L,L+N)
        def infer(inputs):
            data,idx=inputs
            return torch.cat([net(data[a,:,None],None,a,mode='all').squeeze(-1)
                              for a in idx.split(256)]).numpy()
    else:
        with np.load(train.CACHE/f'{tag}_{name}_42.npz') as z:
            assert str(z['version'])==train.VERSION
            config=json.loads(str(z['trials']))[int(z['selected'])]['config']
            expected=z['pred']
        features=train.inputs(w,s,split,day,name,config)
        net,meta=train.fit(name,config,seed,features,y,n,nv,train.CONFIG)
        epochs=meta['epochs']
        def prepare():
            return features
        def infer(inputs):
            return train.predict(net,inputs,L,L+N,256).numpy()
    elapsed=perf_counter()-t0
    net.eval()
    args=prepare()
    with torch.no_grad():
        pred=infer(args)
        np.testing.assert_allclose(pred,expected,atol=2e-5,rtol=2e-5)
        samples=[]
        for j in range(11):
            tic=perf_counter()
            infer(args)
            samples.append((perf_counter()-tic)*1000)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    return dict(model=name,fit_and_prep_s=elapsed,epochs=epochs,parameters=sum(a.numel() for a in net.parameters())+
        (beta.size if name=='v9' else 0),windows=N,batch_median_ms=np.median(samples),batch_p90_ms=np.quantile(samples,.9),
        amortized_us=np.median(samples)*1000/N,process_peak_mib=rss,
        repeat_max_abs_diff=float(abs(pred-expected).max()))


if __name__=='__main__':
    folder=OUT/'speed'
    folder.mkdir(exist_ok=True)
    names=['v9','saraf','linear','dlinear','cycle','raft','lstm','patch','kae']
    if len(sys.argv)>1:
        names=sys.argv[1:]
    with get_context('spawn').Pool(1,maxtasksperchild=1) as pool:
        for r in pool.imap(bench,names,chunksize=1):
            print(r,flush=True)
            (folder/(r['model']+'.json')).write_text(json.dumps(r,indent=2))
    pd.DataFrame([json.loads(f.read_text()) for f in sorted(folder.glob('*.json'))]).to_csv(OUT/'efficiency.csv',index=False)
