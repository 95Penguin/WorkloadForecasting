"""CPU, univariate, 12-lead SARAF adaptation. Requires the pinned official source."""
from experiments.holdout_v13 import ROOT,OUT,jobs,cohort,key
from utils.windows import make_windows
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from functools import lru_cache
from time import perf_counter
import sys,hashlib,importlib.util
import torch
import pandas as pd
import numpy as np

SOURCE=ROOT/'.cache/SARAF'
SEEDS=[42,7,2026]


@lru_cache(maxsize=1)
def upstream():
    for fn,h in [('layers/Retrieval.py','fb664a004743d9bf7279be93b86c791e513fa41b1f2edf970e2397c432818348'),
                 ('models/SARAF.py','24e3487053d3a33920da58052b7a266183f86352770cc1e4ed456f27eeb3dc83')]:
        if hashlib.sha256((SOURCE/fn).read_bytes()).hexdigest()!=h:
            raise ValueError('Expected SARAF commit 7b49aa8aabb38e8fe63adbc3146b1890958bf3ca')
    sys.path.insert(0,str(SOURCE))
    try:
        spec=importlib.util.spec_from_file_location('upstream_saraf',SOURCE/'models/SARAF.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Model
    finally:
        sys.path.pop(0)


def network(length,k,day):
    cfg=SimpleNamespace(use_gpu=False,task_name='long_term_forecast',seq_len=length,pred_len=12,
        enc_in=1,features='S',n_period=1,topm=k,time_aware_weight=.5,freq='30min' if day==48 else 't')
    net=upstream()(cfg)
    net.rt.steps_per_day=day
    return net


def mmr(sim,k,lam,sigma,seed):
    """Batched version of author's stochastic MMR, using minimum gap to chosen scores."""
    rng=torch.Generator().manual_seed(seed)
    used=torch.zeros_like(sim,dtype=torch.bool)
    idx=torch.zeros((len(sim),1),dtype=torch.long)
    gap=torch.full_like(sim,torch.inf)
    for j in range(k):
        if j:
            score=lam*sim-(1-lam)*(1-gap)
            prob=(score.masked_fill(used,-torch.inf)/.1).softmax(1)
            idx=torch.multinomial(prob,1,generator=rng)
        used.scatter_(1,idx,True)
        gap=torch.minimum(gap,(sim-sim.gather(1,idx)).abs())
    weights=torch.exp(-.5*((1-sim)/sigma)**2)*used
    return weights/weights.sum(1,keepdim=True).clamp_min(1e-12)


def prepare(s,w,day,L,k):
    rt=network(L,k,day).rt
    use=w.train|w.validation|w.test
    t=w.origins[use]
    n=int(w.train.sum())
    x=torch.tensor(w.history[use,-L:],dtype=torch.float32)
    train_y=torch.tensor(w.target[w.train],dtype=torch.float32)
    sta=rt.compute_stationarity_scores(x[:n,:,None]).mean().item()
    sig=rt.compute_adaptive_sigma(sta)
    lam=rt.compute_adaptive_lambda(sta)
    dates=pd.DatetimeIndex(s.start+(t-L+1+L//2)*np.timedelta64(1440//day,'m'))
    marks=torch.tensor(np.column_stack([dates.year,dates.month,dates.day,dates.weekday,
                                        dates.hour,dates.minute]),dtype=torch.float32)[:,None,:]
    q=torch.nn.functional.normalize(x-x.mean(1,keepdim=True),dim=1)
    times=torch.tensor(t)
    values,indices=[],[]
    for i in range(0,len(q),192):
        idx=slice(i,i+192)
        bonus=rt.compute_time_aware_bonus(marks[idx],marks[:n],torch.device('cpu'))
        sim=.5*(q[idx]@q[:n].T+bonus)
        if i<n:
            tr=times[i:min(n,i+192)]
            sim[:len(tr)].masked_fill_((tr[:,None]-times[None,:n]).abs()<L+12,-torch.inf)
        v,j=sim.topk(100,dim=1)
        assert torch.isfinite(v).all()
        values.append(v)
        indices.append(j)
    return x,torch.cat(values),torch.cat(indices),train_y-train_y[:,-1:],lam,sig


def lookup(data,k,seed):
    x,sim,idx,fut,lam,sig=data
    weight=mmr(sim,k,lam,sig,seed)
    out=[]
    for a,b in zip(weight.split(512),idx.split(512)):
        out.append((a[...,None]*fut[b]).sum(1))
    return torch.cat(out)[None,:,:,None]


def fit(data,day,k,seed,n,nv,y):
    x=data[0]
    torch.manual_seed(seed)
    net=network(x.shape[1],k,day)
    net.retrieval_temporal_dict={'all':lookup(data,k,seed)}
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=3)
    best=float('inf')
    def forward(ix):
        return net(x[ix,:,None],None,ix,mode='all').squeeze(-1)
    for e in range(1,81):
        net.train()
        for ix in torch.randperm(n).split(256):
            opt.zero_grad(set_to_none=True)
            ((forward(ix)-y[ix])**2).mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            err=(forward(torch.arange(n,n+nv))-y[n:]).abs().mean().item()
        if not np.isfinite(err):
            raise ValueError('Invalid prediction')
        sched.step(err)
        if err<best:
            best,chosen=err,e
            state={key:v.clone() for key,v in net.state_dict().items()}
        elif e-chosen>=8:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        pred=forward(torch.arange(n+nv,len(x))).numpy()
    return pred,best,chosen,e,sum(v.numel() for v in net.parameters())


def run(job):
    torch.set_num_threads(1)
    s,i,split,day=job
    filename=OUT/'saraf'/(key(job)+'.npz')
    if filename.exists():
        return filename.stem+' saved'
    start=perf_counter()
    w=make_windows(s.values,split,day)
    res=dict(t=w.origins[w.test])
    n,nv=int(w.train.sum()),int(w.validation.sum())
    y=torch.tensor(w.target[w.train|w.validation],dtype=torch.float32)
    best={seed:np.inf for seed in SEEDS}
    trials=[]
    for L,k in ((day//2,10),(day,20)):
        tick=perf_counter()
        data=prepare(s,w,day,L,k)
        prep=perf_counter()-tick
        for seed in SEEDS:
            tick=perf_counter()
            pred,val,epoch,steps,params=fit(data,day,k,seed,n,nv,y)
            trials.append([L,k,seed,val,epoch,steps,params,prep,perf_counter()-tick])
            if val<best[seed]:
                best[seed]=val
                res[str(seed)]=pred
                res['length'+str(seed)]=L
    assert all(np.isfinite(res[str(r)]).all() for r in SEEDS)
    tmp=filename.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**res,trials=trials)
    tmp.replace(filename)
    return f'{filename.stem} {perf_counter()-start:.2f}s'


if __name__=='__main__':
    (OUT/'saraf').mkdir(parents=True,exist_ok=True)
    old=list(jobs('all'))
    tasks=old[:1]+old[25:26]+old[1:25]+old[26:]+list(cohort())
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,k in enumerate(pool.map(run,tasks),1):
            print(i,k,flush=True)
