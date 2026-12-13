# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Exploratory weekly-lag controls on the primary datasets, identical support."""
from mechanisms_v3 import *
from analyze_v3 import save
from evaluate_v2 import evaluate


def compare(job):
    s,i,split,day=job
    key=f'{s.dataset}_{s.name}_{i}'
    w=make_windows(s.values,split,day)
    held=w.validation|w.test
    n=w.validation.sum()
    times=w.origins[held][n//2:]
    cut=n-n//2
    context,extra=history_design(w,day)
    with np.load(CACHE/(key+'_mechanisms.npz')) as f:
        local=f['local']
        expected=f['days_7']
    raw=[w.paths[held,0],w.paths[held].mean(1),
         w.recent[held,:3].mean(1)[:,None]+(w.paths[held]-w.levels[held,:,None]).mean(1),
         fit(w,context)]
    branches=[blend(w,day,local,p) for p in raw]
    q=replace(w,train=w.train&(w.origins>=7*day+23))
    score=evaluate(w,s,split,day)
    rows=[]
    variants={'days_1236':[1,2,3,6],'days_1237':[1,2,3,7],
              'days_6':list(range(1,7)), 'lag7':[7], 'equal7':list(range(1,8)),
              'days_7':list(range(1,8))}
    for label,lags in variants.items():
        signals=day_signal(q,day,7,lags=lags,uniform=label=='equal7')
        p=fit(q,context,extra,signals)
        pred=route(times,w.filled,np.stack(branches+[blend(w,day,local,p)],2),cut,day)[0]
        if label=='days_7':
            np.testing.assert_allclose(pred,expected,rtol=1e-7,atol=1e-7)
        rows.append(dict(dataset=s.dataset,series=s.name,fold=i,variant=label,**next(score(pred))))
    return rows


if __name__=='__main__':
    items=[j for j in jobs() if j[-1]==DAY and j[2][0]>7]
    rows=[]
    with ProcessPoolExecutor(2) as pool:
        for entries in pool.map(compare,items):
            print(entries[0]['series'],flush=True)
            rows.extend(entries)
    save('weekly_controls',rows)
