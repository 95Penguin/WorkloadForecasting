"""Audit all V8/V9 replays against V5 and create paired summaries."""
import numpy as np
import pandas as pd
from utils.protocol import ROOT

R=ROOT/'results'
KEY=['dataset','series','fold']
ID=KEY+['seed']
ORDER=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
METRICS=['z_mae','z_rmse','mae','rmse','wape','near','middle','far']


def check(a,b,cols=('z_mae','mae','rmse','wape','windows')):
    x,y=[d.set_index(ID).sort_index()[list(cols)] for d in (a,b)]
    assert x.index.equals(y.index) and not x.index.has_duplicates
    np.testing.assert_allclose(x.values,y.values,rtol=2e-6,atol=1e-9)


def tabulate(folder,tag,d,count,reference):
    assert set(d.seed)=={42,7,2026}
    assert len(d)==75*3*count and d.model.nunique()==count
    assert not d.duplicated(ID+['model']).any()
    assert d.groupby(ID).size().eq(count).all()
    assert d.groupby(KEY).windows.nunique().eq(1).all()
    assert d.groupby(KEY+['model']).size().eq(3).all()
    assert np.isfinite(d[METRICS]).all().all()
    folds=d.groupby(KEY+['model'])[METRICS].mean()
    assert len(folds)==75*count
    avg=folds.groupby(level=[0,3]).mean()
    avg.to_csv(folder/(tag+'_means.csv'))
    folds.to_csv(folder/(tag+'_folds.csv'))
    z=folds.z_mae.unstack()
    rows=[]
    for group,g in z.groupby(level=0):
        for name in g.columns:
            if name==reference:
                continue
            delta=100*(1-g[name]/g[reference])
            rows.append(dict(dataset=group,model=name,reference=reference,
                gain=100*(1-g[name].mean()/g[reference].mean()),wins=(delta>0).sum(),
                folds=len(g),median=delta.median()))
    out=pd.DataFrame(rows)
    out.to_csv(folder/(tag+'_pairs.csv'),index=False)
    return folds


def contrast(folds,model,refs):
    rows=[]
    rng=np.random.default_rng(20261213)
    for ds in ORDER:
        for ref in refs:
            g=folds.loc[ds]
            a,b=[g.xs(k,level='model') for k in (model,ref)]
            assert a.index.equals(b.index)
            gain=100*(1-a.mean()/b.mean())
            row=dict(dataset=ds,reference=ref,wins=(a.z_mae<b.z_mae).sum(),folds=len(a),**gain.to_dict())
            if ds in ('MQPS','ChronoGraph','ChronoGraph30'):
                j=rng.integers(0, a.index.get_level_values(0).nunique(),
                               size=(10000,a.index.get_level_values(0).nunique()))
                x,y=[v.z_mae.groupby(level=0).mean().to_numpy()[j].mean(1) for v in (a,b)]
                row['lo'],row['hi']=np.quantile(100*(1-x/y),[.025,.975])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    out=R/'v9'
    for stage in ['validation','test']:
        anchor=pd.read_csv(R/'v5'/(stage+'_runs.csv'),low_memory=False).query('model=="dual"').copy()
        anchor['seed']=anchor.seed.astype(int)
        def read(version):
            files=sorted((R/version/stage).glob('*.csv'))
            assert len(files)==75
            d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
            scale=anchor.set_index(ID).eval('mae / z_mae')
            d['z_rmse']=d.rmse.to_numpy()/scale.reindex(pd.MultiIndex.from_frame(d[ID])).to_numpy()
            return d
        v8=read('v8')
        check(v8.query('model=="dual"'),anchor)
        tabulate(R/'v8',stage,v8,3,'dual')
        v9=read('v9')
        tabulate(out,stage,v9,16,'dual_original')
    for mode in ['dual','smooth']:
        check(v8[v8.model==mode],v9[v9.model==mode+'_original'])
    controls=pd.read_csv(out/'control_runs.csv')
    for protocol in ('warm','cold'):
        d=controls[controls.protocol==protocol]
        folds=tabulate(out,protocol,d,10,'original')
        refs=[x for x in sorted(d.model.unique()) if x!='fixed']
        report=contrast(folds,'fixed',refs)
        report.to_csv(out/(protocol+'_contrasts.csv'),index=False)
        if protocol=='warm':
            check(d.query('model=="fixed"'),v9.query('model=="dual_fixed"'))
            print(report.query("reference in ['original','single','swap']").round(3).to_string(index=False))
        else:
            audit=pd.read_csv(R/'cold_audit/folds.csv').rename(columns={'mid':'middle'}).set_index(KEY+['model'])
            old=audit.xs('dual',level='model').sort_index()
            cold=folds.loc[['MQPS','Humas','MicroSS']].sort_index()
            ctrl=cold.xs('original',level='model')
            assert ctrl.index.equals(old.index)
            np.testing.assert_allclose(ctrl[METRICS],old[METRICS],rtol=2e-6,atol=1e-9)
            added=cold.loc[cold.index.get_level_values('model').isin(['single','fixed'])]
            added=added.rename(index={'single':'single_fixed'},level='model')
            combined=pd.concat([audit,added])
            combined.groupby(level=[0,3]).mean().to_csv(out/'cold_baselines.csv')
            print(combined.z_mae.unstack().groupby(level=0).mean().T.round(6))


if __name__=='__main__':
    main()
