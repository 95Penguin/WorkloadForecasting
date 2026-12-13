# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Audit and score matching, online feedback and new baselines on identical masks."""
from mechanisms_v3 import ROOT,CACHE,jobs
from evaluate_v2 import evaluate,summarize
from forecast import make_windows
from adaptive import discounted,fixed_prior
import csv
from collections import defaultdict
import numpy as np


def save(name,rows):
    path=ROOT/(name+'.csv')
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def motivation(w,x,day,experts,weights,with_branch,without_branch):
    a,b=x[:-day],x[day:]
    good=np.isfinite(a)&np.isfinite(b)
    daily=np.corrcoef(a[good],b[good])[0,1]
    # Candidate histories and levels entirely precede the query. Condition on
    # two close prefixes, then examine the dispersion of their known suffixes.
    now=w.recent-w.recent[:,:3].mean(1,keepdims=True)
    dist=np.abs(w.prefixes-w.levels[:,:,None]-now[:,None,:]).mean(2)
    order=dist.argsort(1)[:,:2]
    threshold=np.quantile(np.sort(dist[w.train],axis=1)[:,1],.25)
    close=np.sort(dist,axis=1)[:,1]<=threshold
    deltas=w.paths-w.levels[:,:,None]
    paired=np.take_along_axis(deltas,order[:,:,None],axis=1)
    spread=np.abs(paired[:,0]-paired[:,1]).mean(1)
    limit=np.median(spread[w.train & close])
    high=close & (spread>limit)
    low=close & ~high
    path=paired.mean(1)+w.recent[:,:3].mean(1,keepdims=True)
    err=np.abs(path-w.target).mean(1)
    def avg(mask):
        pick=mask&w.test
        return err[pick].mean() if pick.any() else np.nan
    out=dict(daily_r=daily,close_n=(close&w.test).sum(),low_n=(low&w.test).sum(),
             high_n=(high&w.test).sum(),low_error=avg(low),high_error=avg(high),
             far_error=avg(~close),close_error=avg(close))
    # Does dispersion specifically affect the incremental utility of the fifth
    # branch, or only indicate that this is a difficult window for any method?
    actual=w.target[w.test]
    base_err=np.abs(without_branch-actual).mean(1)
    full_err=np.abs(with_branch-actual).mean(1)
    for key,mask in [('low',low[w.test]),('high',high[w.test])]:
        out[key+'_no_match']=base_err[mask].mean() if mask.any() else np.nan
        out[key+'_full']=full_err[mask].mean() if mask.any() else np.nan
    # Match windows by training quartile of recent volatility and by prefix
    # distance (four bins inside close). Never stratify on a future outcome.
    vol=np.abs(np.diff(w.recent,axis=1)).mean(1)
    second=np.sort(dist,axis=1)[:,1]
    def bins(z):
        return np.searchsorted(np.quantile(z[w.train & close],[.25,.5,.75]),z[w.test])
    bucket=4*bins(vol)+bins(second)
    pairs=[]
    for bkt in range(16):
        l=low[w.test]&(bucket==bkt)
        h=high[w.test]&(bucket==bkt)
        size=min(l.sum(),h.sum())
        if size<3:
            continue
        pairs.append((size,*[a[mask].mean() for a in (err[w.test],base_err,full_err) for mask in (l,h)]))
    out['balanced_n_per_group']=sum(p[0] for p in pairs)
    for j,field in enumerate(('proxy_low','proxy_high','base_low','base_high','full_low','full_high'),1):
        out[field]=sum(p[0]*p[j] for p in pairs)/out['balanced_n_per_group'] if pairs else np.nan
    # Per-day retrospective winner. Exclude days with less than half coverage.
    idx=w.origins[w.test]//day
    losses=abs(experts-w.target[w.test,:,None])
    daily_errors=[]
    trace=[]
    for d in np.unique(idx):
        mask=idx==d
        if mask.sum()<day//2:
            continue
        z=losses[mask].mean(0).reshape(3,4,5).mean(1)
        daily_errors.append(z)
        for g in range(3):
            mean_weight=weights[mask,g*4].mean(0)
            trace.append(dict(day=int(d+1),group=g+1,winner=int(z[g].argmin()),
                              **{f'mae_{i}':v for i,v in enumerate(z[g])},
                              **{f'weight_{i}':v for i,v in enumerate(mean_weight)}))
    win=np.stack(daily_errors).argmin(2)
    out.update(days=len(win),near_far_differ=(win[:,0]!=win[:,2]).sum(),
               changes=(win[:-1]!=win[1:]).sum(),pairs=3*(len(win)-1))
    return out,trace


def run():
    previous={}
    for file in ('fallback_metrics','holdout_metrics'):
        with (ROOT.parent/'v2'/(file+'.csv')).open() as f:
            for r in csv.DictReader(f):
                if r['group']=='all' and r['model'] in ('fallback','simple','no_match'):
                    previous[r['dataset'],r['series'],int(r['fold']),r['model']]=float(r['z_mae'])
    metrics,knobs,audit,why,trace,params=[],[],[],[],[],[]
    for s,i,split,day in jobs():
        key=f'{s.dataset}_{s.name}_{i}'
        info=dict(dataset=s.dataset,series=s.name,fold=i)
        w=make_windows(s.values,split,day)
        held=w.validation|w.test
        n=w.validation.sum()
        score=evaluate(w,s,split,day)
        audit.append(dict(**info,days=len(s.values)//day,train_end=split[0],val_end=split[1],
                          test_end=split[2],missing=np.isnan(s.values).sum(),train_n=w.train.sum(),
                          validation_n=n,test_n=w.test.sum(),test_first=str(s.start+np.timedelta64(
                          int((w.origins[w.test][0]+1)*1440//day),'m')),test_last=str(s.start+
                          np.timedelta64(int((w.origins[w.test][-1]+12)*1440//day),'m'))))
        def add(model,p,seed='fixed'):
            for z in score(p):
                if z['group']=='all' and model in ('fallback','simple','no_match'):
                    expected=previous[s.dataset,s.name,i,model]
                    np.testing.assert_allclose(z['z_mae'],expected,rtol=1e-7)
                metrics.append(dict(**info,model=model,seed=seed,**z))
        d={}
        for part in ('mechanisms','tree','retrieval'):
            with np.load(CACHE/f'{key}_{part}.npz') as cache:
                np.testing.assert_array_equal(cache['origins'],w.origins[held])
                d.update({k:cache[k] for k in cache.files if k!='origins'})
        local=d['local']
        for name in ('lightgbm','knn','dtw_knn','raft_42','raft_7','raft_2026'):
            p=d[name].astype(float)
            m,seed=('raft',name.split('_')[1]) if name.startswith('raft') else (name,'fixed')
            add(m,p[n:],seed)
            prior=fixed_prior(w,local,p)
            add(m+'_online',discounted(w,day,local,p,prior)[0],seed)
        for name in ('fallback','equal','inverse_mae','hedge','compact','simple','no_match','raw_groups_3'):
            add(name,d[name])
        for j,name in enumerate(['yesterday_online','daily_mean_online','delta_mean_online','context_online','shift_online']):
            add(name,d['test_experts'][:,:,j])
        for k,v in d.items():
            if k.split('_')[0] not in ('beta','scales','decay','days','radius','groups','inner','raw'):
                continue
            kind,setting=k.rsplit('_',1)
            z=next(score(v))
            knobs.append(dict(**info,factor=kind,setting=setting,**z))
        params.append(dict(**info,knn_k=int(d['knn_k']),dtw_k=int(d['dtw_k']),
                      depth_n=int(d.get('depth_train_n',0)),eta=float(d['hedge_eta']),
                      tree_iterations=' '.join(map(str,d['tree_rounds'])),
                      raft_epochs=' '.join(str(int(d[f'epoch_{s}'])) for s in (42,7,2026))))
        analysis,days=motivation(w,s.values[:split[0]*day],day,d['test_experts'],d['test_weights'],
                                 d['fallback'],d['no_match'])
        why.append({**info,**analysis})
        trace.extend({**info,**r} for r in days)
    groups=defaultdict(list)
    for r in knobs:
        groups[r['dataset'],r['factor'],r['setting']].append(r)
    sensitivity=[]
    for (ds,factor,setting),rr in groups.items():
        sensitivity.append(dict(dataset=ds,factor=factor,setting=setting,folds=len(rr),
                          windows=sum(r['windows'] for r in rr),
                          **{k:np.mean([r[k] for r in rr]) for k in ('z_mae','z_rmse','mae','mase','wape_pct')}))
    for name,data in (('metrics',metrics),('summary',list(summarize(metrics))),('partitions',audit),
                      ('sensitivity',sensitivity),('sensitivity_folds',knobs),('motivation',why),
                      ('daily_trace',trace),('parameters',params)):
        save(name,data)
    print(len(metrics),'metric rows',len(knobs),'sensitivity rows',len(trace),'daily lead groups')


if __name__=='__main__':
    run()
