# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Replay each fold, vary one knob, and retain branch-level evidence."""
import os
for name in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import argparse
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from datasets import DAY,HORIZON as H,check_files,mqps,humas,micross
from adaptive import external,discounted,fixed_prior,align,match,SCALES
from forecast import LONG,RECENT,make_windows,predict_step
from fallback_v2 import route
ROOT=Path(__file__).resolve().parent/'results'/'v3'
CACHE=ROOT/'cache'


def jobs():
    check_files()
    for s in [*humas(),*mqps(),*micross(),*external(),*external(True)]:
        day=48 if s.dataset.startswith('ChronoGraph') else DAY
        for i,split in enumerate(s.splits,1):
            yield s,i,split,day


def history_design(w,day):
    t=w.origins
    now=w.history[:,-LONG:][:,::-1]
    past=w.filled[t[:,None,None]-day*np.arange(1,4)[None,:,None]-np.arange(LONG)]
    context=(now[:,RECENT:],past.reshape(len(t),-1),w.levels,w.paths.reshape(len(t),-1))
    delta=w.paths-w.levels[...,None]
    interactions=[(3*match(w,now,past,k)[0]-1)[...,None]*delta for k in SCALES]
    return context,interactions


def fit(w,context,extra=(),scan=()):
    return np.column_stack([predict_step(w,(*context,*(a[:,:,h] for a in extra),
                                  *(b[0][:,h] for b in scan)),h,with_validation=True)
                            for h in range(H)])


def blend(w,day,local,p,hours=(2,12)):
    n=int(w.validation.sum())
    times=w.origins[w.validation|w.test]
    first=w.validation & (w.origins<times[n//2])
    warm=replace(w,validation=first,test=(w.validation&~first)|w.test)
    def adjust(q):
        return discounted(q,day,local,p,fixed_prior(q,local,p),hours)[0]
    return np.vstack([adjust(warm)[:n-first.sum()],adjust(w)])


def day_signal(w,day,k,*,lags=None,uniform=False):
    # Change only pool depth for the new transfer signal; keep 3-day context.
    # Same 7-day minimum age for all five fits, with training-only bandwidth.
    t=w.origins
    offsets=np.arange(1,k+1) if lags is None else np.array(lags)
    if np.any((offsets<1)|(offsets>7)):
        raise ValueError("Expected historical days 1 through 7")
    anchors=t[:,None]-offsets*day
    past=w.filled[np.maximum(anchors[...,None]-np.arange(24),0)]
    levels=past[:,:,:3].mean(2)
    now=w.history[:,-24:][:,::-1]
    diff=past-levels[:,:,None]-(now-now[:,:3].mean(1,keepdims=True))[:,None,:]
    changes=w.filled[np.maximum(anchors[...,None]+np.arange(1,H+1),0)]-levels[:,:,None]
    reference=(w.paths-w.levels[...,None]).mean(1)
    rows=[]
    for size in SCALES:
        d=np.abs(diff[:,:,:size]).mean(2)
        score=np.exp((d.min(1,keepdims=True)-d)/max(np.median(d[w.train]),1e-6))
        weight=np.full_like(score,1/len(offsets)) if uniform else score/score.sum(1,keepdims=True)
        rows.append(((weight[...,None]*changes).sum(1)-reference,))
    return rows


def loss_tensor(origins,obs,experts,cut,day,half_hours=24):
    due=origins[:,None]+np.arange(1,H+1)
    i,j=np.where(due<=origins[-1])
    losses=np.zeros((origins[-1]-origins[0]+1,H,experts.shape[-1]))
    losses[due[i,j]-origins[0],j]=abs(obs[due[i,j],None]-experts[i,j])
    decay=1. if half_hours is None else .5**(24/(day*half_hours))
    for t in range(1,len(losses)):
        losses[t]+=decay*losses[t-1]
    return losses[origins[cut:]-origins[0]]


def mixture(x,loss,groups=3,beta=24,mode='relative'):
    pooled=loss.reshape(len(loss),groups,H//groups,-1).sum(2)
    minimum=pooled.min(2,keepdims=True)
    if mode=='relative':
        raw=np.exp(-beta*(pooled-minimum)/np.maximum(minimum,1e-9))
    elif mode=='inverse':
        raw=1/np.maximum(pooled,1e-9)
    elif mode=='hedge':
        raw=np.exp(-beta*(pooled-minimum))
    else:
        raise ValueError(mode)
    weight=np.repeat(raw/raw.sum(2,keepdims=True),H//groups,axis=1)
    return (weight*x).sum(2),weight


def replay(w,day,experts):
    held=w.validation|w.test
    start=w.validation.sum()//2
    origins=w.origins[held][start:]
    cut=w.validation.sum()-start
    def losses(hours=24):
        return loss_tensor(origins,w.filled,experts,cut,day,hours)
    x=experts[cut:]
    loss=losses()
    base,weights=mixture(x,loss)
    np.testing.assert_allclose(base,route(origins,w.filled,experts,cut,day)[0],rtol=1e-8,atol=1e-8)
    out={'fallback':base,'equal':x.mean(2),'inverse_mae':mixture(x,loss,mode='inverse')[0]}
    # Standard Hedge has one learning rate and un-discounted accumulated losses.
    # Tune rate on the second half of validation, never on test labels.
    val_t=origins[:cut]
    val=experts[:cut]
    val_loss=loss_tensor(val_t,w.filled,val,0,day,None)
    actual=w.target[w.validation][start:]
    rates=(.01,.1,1.,10.,100.)
    eta=min(rates,key=lambda a:np.abs(mixture(val,val_loss,beta=a,mode='hedge')[0]-actual).mean())
    out['hedge']=mixture(x,losses(None),beta=eta,mode='hedge')[0]
    out['hedge_eta']=eta
    for b in (4,8,16,24,32):
        out[f'beta_{b}']=mixture(x,loss,beta=b)[0]
    for g in (1,2,3,6,12):
        out[f'groups_{g}']=mixture(x,loss,groups=g)[0]
    for h in (1,2,6,12,24,48):
        out[f'decay_{h}']=mixture(x,losses(h))[0]
    # Same five already-corrected branches, removing specific experts.
    for name,cols in [('compact',[1,3,4]),('simple',[0,1,2]),('no_match',[0,1,2,3])]:
        out[name]=mixture(x[:,:,cols],loss[:,:,cols])[0]
    out['test_weights']=weights
    return out


def one(job):
    s,i,split,day=job
    path=CACHE/f'{s.dataset}_{s.name}_{i}_mechanisms.npz'
    w=make_windows(s.values,split,day)
    held=w.validation|w.test
    n=int(w.validation.sum())
    cut=n-n//2
    context,extra=history_design(w,day)
    local=fit(w,(context[0],))
    raw=[w.paths[held,0],w.paths[held].mean(1),
         w.recent[held,:3].mean(1)[:,None]+(w.paths[held]-w.levels[held,:,None]).mean(1),
         fit(w,context)]
    radius=day//48
    base=fit(w,context,extra,align(w,day,radius)[0])
    raw.append(base)
    experts=np.stack([blend(w,day,local,p) for p in raw],2)
    out=replay(w,day,experts)
    origins=w.origins[held][n//2:]
    def score(branches):
        return route(origins,w.filled,branches,cut,day)[0]
    def fifth(p):
        return score(np.concatenate([experts[:,:,:4],blend(w,day,local,p)[:,:,None]],2))
    for name,indices in [('short',[0]),('medium',[1]),('long',[2]),('pair',[0,2]),('all',[0,1,2])]:
        out['scales_'+name]=fifth(fit(w,context,[extra[j] for j in indices]))
    for r in ((0,3,6,9,12) if day==DAY else (0,1,2)):
        out[f'radius_{r*1440//day}']=out['fallback'] if r==radius else fifth(
            fit(w,context,extra,align(w,day,r)[0]))
    for h in (1,2,6,12,24):
        out[f'inner_{h}']=score(np.stack([blend(w,day,local,p,(h,)) for p in raw],2))
    for g in (1,3,6,12):
        # Isolate the benefit of adaptive selection from per-predictor correction.
        untreated=np.stack(raw,2)[n//2:]
        lost=loss_tensor(origins,w.filled,untreated,cut,day)
        out[f'raw_groups_{g}']=mixture(untreated[cut:],lost,groups=g)[0]
    if split[0]>7:
        restricted=replace(w,train=w.train & (w.origins>=7*day+23))
        out['depth_train_n']=restricted.train.sum()
        for k in (1,2,3,5,7):
            out[f'days_{k}']=fifth(fit(restricted,context,extra,day_signal(restricted,day,k)))
    out.update(test_experts=experts[cut:],local=local,origins=w.origins[held])
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**out)
    tmp.replace(path)
    return path.stem


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    todo=[j for j in jobs() if not args.resume or not (CACHE/f'{j[0].dataset}_{j[0].name}_{j[1]}_mechanisms.npz').exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for name in pool.map(one,todo):
            print(name,flush=True)
