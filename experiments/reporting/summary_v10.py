"""Verify replay alignment and report paired fold-level effects for V10."""
import numpy as np
import pandas as pd
from utils.protocol import ROOT

OUT=ROOT/'results/v10'
KEY=['dataset','series','fold']
ID=KEY+['seed','protocol','model']
METRICS=['z_mae','z_rmse','mae','rmse','wape_pct','under_pct']
ORDER=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']


def audit(data,trials):
    assert not data.duplicated(ID+['group']).any()
    assert data.groupby(KEY+['group']).points.nunique().eq(1).all()
    d=data.query("group=='all'").copy()
    assert d.groupby(KEY).ngroups==75 and np.isfinite(d[['z_mae','mae','rmse']]).all().all()
    assert d.groupby(KEY+['protocol']).model.nunique().unstack().eq(
        pd.Series({'warm':15,'cold':9}),axis=1).all().all()
    simple={'equal','centered','dtw','pearson','euclidean','split_l2','val_choice'}
    for (_,_,_,_,m),z in d.groupby(KEY+['protocol','model']):
        assert set(z.seed)==({0} if m in simple else {7,42,2026})
    old=pd.read_csv(OUT.parent/'v9/control_runs.csv')
    old['model']=old.model.replace({'fixed':'v9','original':'v5'})
    ref=d[d.model.isin(['v9','v5','single'])].set_index(ID).sort_index()
    prev=old.set_index(ID).loc[ref.index].rename(columns={'wape':'wape_pct'})
    cols=['windows','z_mae','z_rmse','mae','rmse','wape_pct']
    np.testing.assert_allclose(ref[cols],prev[cols],atol=1e-8,rtol=2e-6)
    assert trials.groupby(KEY).best_method.sum().eq(1).all()
    assert trials.groupby(KEY+['model']).selected.sum().eq(1).all()
    assert trials.groupby(KEY).size().eq(31).all()
    best=trials[trials.best_method].set_index(KEY)
    np.testing.assert_allclose(best.val.sort_index(),trials.groupby(KEY).val.min())
    for protocol,g in d.groupby('protocol'):
        z=g.pivot_table(index=KEY,columns='model',values='z_mae')
        np.testing.assert_allclose(z.val_choice,[z.loc[k,best.loc[k,'model']] for k in z.index])
    print('Matched',len(ref),'V9-era seed records. Test windows:',
          d.query("model=='v9' and protocol=='warm' and seed==42").windows.sum())


def compare(folds):
    out=[]
    for (ds,protocol,scene),d in folds.groupby(['dataset','protocol','group']):
        modes=list(d.model.unique())
        pairs=[('v9',m) for m in modes if m!='v9']
        if protocol=='warm':
            pairs.extend([('rolling_matched','fixed_bank'),('fixed_feedback','fixed_both'),
                          ('fixed_bank','fixed_both')])
        for candidate,reference in pairs:
            a,b=[d[d.model==k].set_index(KEY).sort_index() for k in (candidate,reference)]
            assert a.index.equals(b.index)
            valid=a.points>0
            a,b=a[valid],b[valid]
            delta=100*(1-a.z_mae/b.z_mae.replace(0,np.nan))
            row=dict(dataset=ds,protocol=protocol,group=scene,candidate=candidate,
                     reference=reference,folds=len(a),wins=(a.z_mae<b.z_mae).sum(),
                     points=a.points.sum(),median_pct=delta.median())
            for k in METRICS:
                mask=np.isfinite(a[k])&np.isfinite(b[k])
                mean_b=b.loc[mask,k].mean()
                row[k+'_gain']=100*(1-a.loc[mask,k].mean()/mean_b) if mean_b>0 else np.nan
            if len(a) and b.z_mae.sum()>0:
                row['point_weighted_gain']=100*(1-(a.z_mae*a.points).sum()/(b.z_mae*b.points).sum())
            out.append(row)
    return pd.DataFrame(out)


def diagnostics():
    d=pd.read_csv(OUT/'diagnostics.csv')
    assert len(d)==75*3*2*9
    q=d.groupby(KEY+['branch','stratum'],as_index=False).mean(numeric_only=True)
    q.to_csv(OUT/'strata_folds.csv',index=False)
    rows=[]
    for (ds,branch,st),g in q.groupby(['dataset','branch','stratum']):
        z=g[g.points>0]
        row=dict(dataset=ds,branch=branch,stratum=st,folds=len(z),points=z.points.sum(),
                 min_points=z.points.min(),share=g.points.sum()/g.total.sum())
        for k in ['lose','neff','share_below_1_5','branch_mae','local_mae','v9','v5']:
            row[k]=z[k].mean()
        row['v9_gain']=100*(1-row['v9']/row['v5']) if row['v5']>0 else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'strata.csv',index=False)
    # Same fold/seed, supported on both sides. Never treat individual leads as iid.
    contrast=[]
    for (ds,branch),g in d.groupby(['dataset','branch']):
        for x,y in [('high','low'),('low_concentrated','low_diffuse'),
                    ('low_neff_le_1_5','low_neff_gt_1_5')]:
            z=g.pivot(index=KEY+['seed'],columns='stratum',values=['points','lose'])
            for threshold in [1,100]:
                subset=z[(z.points[x]>=threshold)&(z.points[y]>=threshold)]
                diff=(subset.lose[x]-subset.lose[y]).groupby(level=KEY).mean()
                contrast.append(dict(dataset=ds,branch=branch,left=x,right=y,min_points=threshold,
                      folds=len(diff),paired_seeds=len(subset),positive=(diff>0).sum(),
                      loss_rate_gap_pp=100*diff.mean()))
    pd.DataFrame(contrast).to_csv(OUT/'strata_pairs.csv',index=False)


def main():
    data=pd.read_csv(OUT/'runs.csv')
    trials=pd.read_csv(OUT/'trials.csv')
    audit(data,trials)
    folds=data.groupby(KEY+['protocol','model','group'],as_index=False)[METRICS+['points','windows']].mean()
    folds.to_csv(OUT/'folds.csv',index=False)
    folds.groupby(['dataset','protocol','model','group'])[METRICS].mean().to_csv(OUT/'means.csv')
    pairs=compare(folds)
    pairs.to_csv(OUT/'pairs.csv',index=False)
    for protocol in ['warm','cold']:
        g=pairs[(pairs.group=='all')&(pairs.protocol==protocol)&(pairs.candidate=='v9')]
        print(protocol,g.pivot(index='reference',columns='dataset',values='z_mae_gain')[ORDER].round(3))
    diagnostics()


if __name__=='__main__':
    main()
