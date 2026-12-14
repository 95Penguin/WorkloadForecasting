"""Aggregate the 20+30 services by service, never as two independent datasets."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from models.selection_v15 import predictions

OUT = Path(__file__).resolve().parents[1]/'results/v15'
METRICS = ['zmae','zrmse','mae','rmse','wape','under','peak_under','peak_zmae','negative_pct']
IDENT = ['source','partition','dataset','series','fold']
NAMES = {'ChronoGraph':'CG20','ChronoGraph30':'CG30','CGnew':'CG240'}
N = {'dev':75, 'review':240, 'april':290, 'late':290}
SEEDS = [42,7,2026]


def scores(y, pred, scale, mean, threshold):
    actual = y*scale+mean
    high = actual>threshold
    err = y-pred
    ab = abs(err)
    low = np.maximum(err,0)
    def pct(x, ref):
        return 100*x.sum()*scale/ref.sum() if ref.sum()>1e-9 else np.nan
    return dict(zmae=ab.mean(),zrmse=np.sqrt((err**2).mean()),mae=ab.mean()*scale,
        rmse=np.sqrt((err**2).mean())*scale,wape=pct(ab,actual),under=pct(low,actual),
        peak_under=pct(low[high],actual[high]),peak_zmae=ab[high].mean() if high.any() else np.nan,
        negative_pct=100*((pred*scale+mean)<-1e-8).mean(),windows=len(y),peak_points=high.sum())


def read(scope):
    old=scope in ('dev','review')
    part='old' if old else scope
    rows=[]
    for file in sorted((OUT/'cache').glob('*.npz')):
        source,tail=file.stem.split('_',1)
        name,fold=tail.rsplit('_',1)
        if scope=='dev' and source=='CGnew': continue
        if scope=='review' and source!='CGnew': continue
        if not old and source not in NAMES: continue
        info=dict(source=source,partition=NAMES.get(source,source),series=name,fold=int(fold),
                  dataset='ChronoGraph' if source in NAMES else source)
        with np.load(file) as z:
            day,scale,mean,peak=int(z['day']),float(z['scale']),float(z['mean']),float(z['peak'])
            t,y=z[part+'_t'],z[part+'_y']
            if not old:
                start=100 if part=='april' else 148
                np.testing.assert_array_equal(t,np.arange(start*48,(start+20)*48-12))
            for seed in SEEDS:
                def get(k): return z[f'{part}_{k}_{seed}']
                preds=predictions(t,y,get('v9'),get('select'),day,get('trust'),(peak-mean)/scale)
                preds['pooled']=get('pooled')
                for tag,q in preds.items():
                    assert np.isfinite(q).all()
                    rows.append(dict(**info,method=tag,seed=seed,choice=str(z[f'choice_{seed}']),
                                     **scores(y,q,scale,mean,peak)))
    runs=pd.DataFrame(rows)
    assert len(runs)==N[scope]*3*11 and not runs.duplicated(['dataset','series','fold','method','seed']).any()
    assert runs.query("dataset=='ChronoGraph'").series.nunique()==(50 if scope=='dev' else N[scope])
    if scope=='dev':
        prev=pd.read_csv(OUT.parent/'v14/selection_probe/runs.csv')
        now=runs[runs.method=='B'].copy()
        now['fold']=now.source+'_'+now.series+'_'+now.fold.astype(str)
        for table in (prev[prev.method=='adaptive'],now):
            tmp=table.set_index(['fold','seed']).sort_index()
            if 'ref' not in locals(): ref=tmp
        np.testing.assert_allclose(tmp[['zmae','zrmse']],ref[['zmae','zrmse']],rtol=1e-10)
    return runs


def paired(folds, scope):
    rng=np.random.default_rng(1501)
    rows=[]
    for ds,df in folds.groupby('dataset'):
        for metric in METRICS:
            p=df.pivot(index=['series','fold'],columns='method',values=metric).dropna()
            for ref in ['v9','A','select','pooled','B','fixed25','fixed75']:
                for method in p.columns.drop(ref):
                    a,b=p[method],p[ref]
                    row=dict(dataset=ds,metric=metric,method=method,baseline=ref,n=len(p),
                        wins=(a<b).sum(),ties=(a==b).sum(),mean=a.mean(),reference=b.mean(),
                        gain=100*(1-a.mean()/b.mean()) if b.mean()>1e-12 else np.nan)
                    if metric in ['zmae','zrmse','peak_under'] and method in ('B','B_guard','D','E','C') and ref in ('v9','A','pooled'):
                        u=p[[method,ref]].groupby(level=0).mean().to_numpy()
                        if len(u)>1 and b.mean()>1e-12:
                            ix=rng.integers(len(u),size=(5000,len(u)))
                            num,den=u[ix,0].mean(1),u[ix,1].mean(1)
                            ok=den>1e-12
                            row['lo'],row['hi']=np.quantile(100*(1-num[ok]/den[ok]),[.025,.975])
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize(scope,runs):
    folder=OUT/scope
    folder.mkdir(exist_ok=True,parents=True)
    folds=runs.groupby(IDENT+['method'],as_index=False)[METRICS+['windows','peak_points']].mean()
    means=folds.groupby(['dataset','method'])[METRICS].mean()
    parts=folds.groupby(['partition','method'])[METRICS].mean()
    pairs=paired(folds,scope)
    for k,d in [('runs',runs),('folds',folds),('pairs',pairs),('means',means.reset_index()),('parts',parts.reset_index())]:
        d.to_csv(folder/(k+'.csv'),index=False)
    print(scope, 'test windows',folds[folds.method=='v9'].windows.sum())
    for ref in ['v9','A']:
        a=pairs.query("baseline==@ref and metric in ['zmae','zrmse','peak_under'] ")
        print('Relative reduction versus',ref)
        print(a.pivot(index='method',columns=['dataset','metric'],values='gain').round(3).to_string())
        print(a.query("metric=='zmae'").groupby('method').wins.sum().to_dict())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scopes',nargs='+',choices=list(N))
    for s in cli.parse_args().scopes:
        summarize(s,read(s))
