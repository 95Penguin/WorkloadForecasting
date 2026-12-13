# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Frozen disjoint-service test with a fixed list of variants, no neural sweep."""
import numpy as np
from evaluate_v2 import evaluate, write, summarize, OUT
from forecast import make_windows
from adaptive import external, design, discounted, fixed_prior
from fallback_v2 import route, VARIANTS
from dataclasses import replace

ARMS = ('yesterday','daily_mean','delta_mean','context','shift','zero','single','multi')


def run(s):
    split = s.splits[0]
    day = 48
    w = make_windows(s.values,split,day)
    held = w.validation|w.test
    t = w.origins[held]
    n = w.validation.sum()
    first = w.validation & (w.origins<t[n//2])
    early = replace(w,validation=first,test=(w.validation&~first)|w.test)
    start = first.sum()
    p = design(w,day)[0]
    p['yesterday'] = w.paths[held,0]
    p['daily_mean'] = w.paths[held].mean(1)
    p['delta_mean'] = w.recent[held,:3].mean(1)[:,None]+(w.paths[held]-w.levels[held,:,None]).mean(1)
    forecasts = []
    scores = evaluate(w,s,split,day)
    info = dict(dataset=s.dataset,series=s.name,fold=1)
    rows = []
    for arm in ARMS:
        def adjusted(window):
            prior = fixed_prior(window,p['local'],p[arm])
            return discounted(window,day,p['local'],p[arm],prior)[0]
        val = adjusted(early)[:n-start]
        test = adjusted(w)
        forecasts.append(np.concatenate([val,test]))
        rows.extend({**info,'model':arm+'_online','seed':'fixed',**r} for r in scores(test))
    experts = np.stack(forecasts,2)
    for name,cols in VARIANTS.items():
        pred,g = route(t[start:],w.filled,experts[:,:,cols],n-start,day,name=='frozen')
        rows.extend({**info,'model':name,'seed':'fixed',**r} for r in scores(pred))
        if name=='fallback':
            weights = {**info,**dict(zip(ARMS[:5],g.mean((0,1))))}
    return rows,weights


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reserve = list(external(True))
    assert len(reserve)==30 and not {s.name for s in reserve} & {s.name for s in external()}
    rows,weights = [],[]
    for s in reserve:
        print(s.name,flush=True)
        r,w = run(s)
        rows.extend(r)
        weights.append(w)
    write('holdout_metrics',rows)
    write('holdout_summary',list(summarize(rows)))
    write('holdout_weights',weights)


if __name__=='__main__':
    main()
