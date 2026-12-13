# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Post-hoc stress test. No selection of variants by test-set score."""
import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from dataclasses import replace
import numpy as np
from adaptive import design, discounted, fixed_prior, external
from datasets import DAY,HORIZON as H,check_files,mqps,humas,micross
from evaluate_v2 import OUT, write, evaluate, summarize
from forecast import make_windows


def route(origins, observed, experts, cut, day, frozen=False, return_loss=False):
    """Delayed feedback. Expert axis last. Share weights across neighbouring leads."""
    due = origins[:,None]+np.arange(1,H+1)
    losses = np.zeros((origins[-1]-origins[0]+1,H,experts.shape[-1]))
    i,h = np.where(due<=origins[-1])
    losses[due[i,h]-origins[0],h] = abs(observed[due[i,h],None]-experts[i,h])
    if frozen:
        losses[origins[cut]-origins[0]:]=0
    # One-day half life. Zero losses on missing instants discount all experts equally.
    decay = .5**(1/day)
    for k in range(1,len(losses)):
        losses[k] += decay*losses[k-1]
    loss = losses[origins[cut:]-origins[0]]
    # Pool statistics for the near, middle and distant four leads respectively.
    loss = loss.reshape(len(loss),3,4,-1).sum(2)
    if return_loss:
        return loss
    weights = outer_weights(loss)
    return np.sum(weights*experts[cut:],axis=2), weights


def outer_weights(loss):
    scale = np.maximum(loss.min(2,keepdims=True),1e-9)
    logits = -24*(loss/scale-1)
    raw = np.exp(logits)
    weights = np.repeat(raw/raw.sum(2,keepdims=True),4,axis=1)
    return weights


def run(s,fold,split):
    key = f"{s.dataset}_{s.name}_{fold}"
    day = 48 if s.dataset=='ChronoGraph' else DAY
    w = make_windows(s.values,split,day)
    n = w.validation.sum()
    # First half of validation fits the initial blend. The latter half initializes
    # risk estimates. The base regressions use the original validation penalty.
    origins = w.origins[w.validation|w.test]
    first = w.validation & (w.origins<origins[n//2])
    early = replace(w,validation=first,test=(w.validation&~first)|w.test)
    start = first.sum()
    p,_,_,_,_ = design(w,day)
    held = w.validation|w.test
    p['daily_mean']=w.paths[held].mean(1)
    p['yesterday']=w.paths[held,0]
    p['delta_mean']=w.recent[held,:3].mean(1)[:,None]+(w.paths[held]-w.levels[held,:,None]).mean(1)
    score = evaluate(w,s,split,day)
    info = dict(dataset=s.dataset,series=s.name,fold=fold)
    arms = ['yesterday','daily_mean','delta_mean','context','shift','zero','single','multi']
    forecasts = []
    with np.load(OUT/'classical'/(key+'.npz')) as saved:
        for arm in arms:
            prior = fixed_prior(early,p['local'],p[arm])
            val = discounted(early,day,p['local'],p[arm],prior)[0][:n-start]
            forecasts.append(np.concatenate([val,saved[arm+'_online']]))
    experts = np.stack(forecasts,2)
    rows, usage = [], []
    for label, cols in VARIANTS.items():
        estimate,weights = route(origins[start:],w.filled,experts[:,:,cols],n-start,day,label=='frozen')
        rows.extend({**info,'model':label,'seed':'fixed',**r} for r in score(estimate))
        if label=='fallback':
            usage.append({**info,**dict(zip(arms[:5],weights.mean((0,1))))})
    return rows,usage


VARIANTS = dict(simple=(0,1,2), no_match=(0,1,2,3), with_single=(0,1,2,3,6),
                with_multi=(0,1,2,3,7), with_zero=(0,1,2,3,5),
                frozen=(0,1,2,3,4), fallback=(0,1,2,3,4))


def main():
    check_files()
    rows,usage=[],[]
    for s in [*mqps(),*humas(),*micross(),*external()]:
        for f,split in enumerate(s.splits,1):
            print(s.dataset,s.name,f,flush=True)
            scores,weights=run(s,f,split)
            rows.extend(scores)
            usage.extend(weights)
    write('fallback_metrics',rows)
    write('fallback_summary',list(summarize(rows)))
    write('fallback_weights',usage)


if __name__=='__main__':
    main()
