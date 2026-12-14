"""Fixed last comparison, paired on the same trajectories and target times."""
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.study_v15 import OUT as PRIOR, SEEDS, METRICS, scores, NAMES, N
from experiments.selection_probe import combine
from models.guard_v16 import variants

OUT = PRIOR.parent/'v16'
SCOPES = dict(**N, may=290)
KEY = ['scope','dataset','series','fold','method']


def read(scope):
    directory = OUT/'may_cache' if scope == 'may' else PRIOR/'cache'
    tag = 'old' if scope in ('dev','review') else scope
    for file in sorted(directory.glob('*.npz')):
        source, rest = file.stem.split('_',1)
        series, fold = rest.rsplit('_',1)
        if scope == 'dev' and source == 'CGnew':
            continue
        if scope == 'review' and source != 'CGnew':
            continue
        if tag != 'old' and source not in NAMES:
            continue
        ds = 'ChronoGraph' if source in NAMES else source
        with np.load(file) as z:
            day, scale, mean, peak = int(z['day']),float(z['scale']),float(z['mean']),float(z['peak'])
            t, y = z[tag+'_t'], z[tag+'_y']
            if scope == 'may':
                np.testing.assert_array_equal(t, np.arange(132*48,148*48-12))
            for seed in SEEDS:
                a, b = (z[f'{tag}_{k}_{seed}'] for k in ('v9','select'))
                predictions = variants(t,y,a,b,day,(peak-mean)/scale)
                predictions.update(v9=a,select=b,A=(a+b)/2,B=combine(t,y,a,b,day))
                for method,q in predictions.items():
                    assert np.isfinite(q).all()
                    yield dict(scope=scope,dataset=ds,series=series,fold=int(fold),seed=seed,
                               method=method,**scores(y,q,scale,mean,peak))


def evaluate():
    rows = []
    for scope, expected in SCOPES.items():
        runs = pd.DataFrame(read(scope))
        assert len(runs)==expected*3*8 and not runs.duplicated(KEY+['seed']).any()
        folds = runs.groupby(KEY,as_index=False)[METRICS+['windows','peak_points']].mean()
        if scope != 'may':
            old = pd.read_csv(PRIOR/scope/'folds.csv').assign(scope=scope).set_index(KEY)
            idx = folds.query("method in ['A','B','v9','select']").set_index(KEY)
            np.testing.assert_allclose(idx[METRICS],old.loc[idx.index,METRICS],rtol=1e-7,atol=1e-9)
        rows.append(runs)
        print('checked',scope,expected,flush=True)
    runs = pd.concat(rows,ignore_index=True)
    folds = runs.groupby(KEY,as_index=False)[METRICS+['windows','peak_points']].mean()
    means = folds.groupby(['scope','dataset','method'],as_index=False)[METRICS].mean()
    rng = np.random.default_rng(1601)
    comparisons = []
    for (scope,ds),d in folds.groupby(['scope','dataset']):
        for metric in METRICS:
            p = d.pivot(index=['series','fold'],columns='method',values=metric).dropna()
            for name in p.columns.drop('v16'):
                a,b = p.v16,p[name]
                r = dict(scope=scope,dataset=ds,metric=metric,baseline=name,n=len(p),
                    wins=(a<b).sum(),ties=(a==b).sum(),candidate=a.mean(),reference=b.mean(),
                    gain=100*(1-a.mean()/b.mean()) if b.mean()>1e-12 else np.nan)
                if metric in ('zmae','peak_under','zrmse') and name in ('v9','A','B'):
                    x=p[['v16',name]].groupby(level=0).mean().to_numpy()
                    if len(x)>1:
                        ix=rng.integers(len(x), size=(5000,len(x)))
                        num,den=x[ix,0].mean(1),x[ix,1].mean(1)
                        ok=den>1e-12
                        r['lo'],r['hi']=np.quantile(100*(1-num[ok]/den[ok]),[.025,.975])
                comparisons.append(r)
    pairs=pd.DataFrame(comparisons)
    t=pairs.query("baseline=='v9'").pivot(index=['scope','dataset'],columns='metric',values='gain')
    time=['april','may','late']
    checks=dict(development=(t.loc['dev'].zmae>=0).all(),
                temporal=(t.loc[time].zmae>0).all(),
                peak=(t.loc[time].peak_under>=0).all(),
                vs_fixed=pairs.query("scope in @time and baseline=='A' and metric=='zmae' and gain>0").shape[0]>=2)
    print(t.round(4).to_string())
    print(checks,'selected','V16' if all(checks.values()) else 'V9')
    for key,df in [('runs',runs),('folds',folds),('means',means),('pairs',pairs),
                   ('checks',pd.DataFrame([checks]))]:
        df.to_csv(OUT/(key+'.csv'),index=False)


if __name__ == '__main__':
    evaluate()
