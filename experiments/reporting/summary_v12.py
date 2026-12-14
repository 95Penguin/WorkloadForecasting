"""Paired comparisons on existing folds only. Verify exact agreement with V9/V10."""
from experiments.study_v12 import OUT,CONFIG,GRID,REMOVE
from experiments.summary_v9 import ORDER,KEY
import pandas as pd
import numpy as np

METRICS=['z_mae','z_rmse','mae','rmse','wape_pct','under_pct']
MODELS=list(GRID)+['hours3','hours12','single']+REMOVE


def collect(folder,models,groups):
    files=sorted((OUT/folder).glob('*.csv'))
    if len(files)!=75:
        raise ValueError(f'Only {len(files)}/75 files available')
    d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    fields=KEY+['model','seed']+(['group'] if groups>1 else [])
    assert not d.duplicated(fields).any() and set(d.model)==set(models)
    assert set(d.seed)==set(CONFIG['seeds']) and d.groupby(KEY).ngroups==75
    assert d.groupby(KEY).size().eq(len(models)*3*groups).all()
    return d


def audit(d):
    old=pd.read_csv(OUT.parent/'v10/runs.csv')
    key=KEY+['seed','group']
    for now,prior in [('full','v9'),('no_tilt','v5'),('single','single'),('no_feedback','fixed_feedback')]:
        a=d[d.model==now].set_index(key).sort_index()
        b=old[(old.model==prior)&(old.protocol=='warm')].set_index(key).sort_index()
        assert a.index.equals(b.index)
        cols=['windows','points']+METRICS
        np.testing.assert_allclose(a[cols].values,b[cols].values,rtol=2e-6,atol=1e-8,equal_nan=True)
    assert d.groupby(KEY+['group']).points.nunique().eq(1).all()
    assert np.isfinite(d.loc[d.points>0,['z_mae','z_rmse','mae','rmse']]).all().all()


def main():
    d=collect('runs',MODELS,5)
    audit(d)
    f=collect('fits',GRID,1)
    f.to_csv(OUT/'training.csv',index=False)
    folds=d.groupby(KEY+['group','model'])[METRICS+['points','windows']].mean().reset_index()
    folds.to_csv(OUT/'folds.csv',index=False)
    means=folds.groupby(['dataset','group','model'])[METRICS].mean().reset_index()
    means.to_csv(OUT/'means.csv',index=False)
    pairs=[]
    for (ds,g),z in folds.groupby(['dataset','group']):
        z=z[z.points>0]
        a=z[z.model=='full'].set_index(KEY)
        for name in MODELS[1:]:
            b=z[z.model==name].set_index(KEY)
            assert a.index.equals(b.index)
            ratio=100*(1-a.z_mae/b.z_mae.replace(0,np.nan))
            out=dict(dataset=ds,group=g,comparison=name,folds=len(a),
                     wins=int((a.z_mae<b.z_mae).sum()),median=ratio.median())
            for col in METRICS:
                valid=a[col].notna()&b[col].notna()
                x,y=a.loc[valid,col].mean(),b.loc[valid,col].mean()
                out[col]=100*(1-x/y) if y>0 else np.nan
            pairs.append(out)
    p=pd.DataFrame(pairs)
    p.to_csv(OUT/'pairs.csv',index=False)
    tab=p[p.group=='all']
    print('Fits',len(f),'windows',int(folds.query("group=='all' and model=='full'").windows.sum()))
    print(tab.pivot(index='comparison',columns='dataset',values='z_mae')[ORDER].assign(
          wins=tab.groupby('comparison').wins.sum()).round(3).to_string())
    print(f[f.model=='full'].groupby('dataset').agg({'seconds':'median','best_epoch':'median','epochs':'mean'}))
    print('best at cap',f.assign(bound=f.best_epoch==CONFIG['epochs']).groupby('model').bound.sum())


if __name__=='__main__':
    main()
