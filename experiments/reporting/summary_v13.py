"""Paired service audit. Analysis is read-only on every training checkpoint."""
from experiments.holdout_v13 import OUT,ROOT,key,jobs,cohort,np
from models.selection import combine
from models.transfer import weights
from utils.windows import make_windows
import pandas as pd
import sys

SEEDS=[42,7,2026]
META=['dataset','series','fold']
SCORES=['z_mae','z_rmse','mae','rmse','wape','under','peak_zmae','peak_under','negative_pct']
GAINS=['z_mae','z_rmse','mae','rmse','wape','under','peak_zmae','peak_under']
ORDER=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30','CGnew']


def score_fold(job,external):
    s,i,split,day=job
    name=key(job)
    with np.load(OUT/'main'/(name+'.npz')) as archive:
        d={k:archive[k] for k in archive.files}
    t,y,b,scale,mean=[d[k] for k in ('t','y','local','scale','mean')]
    assert t[-1]+12<len(s.values) and np.all(np.diff(t)>0)
    true=s.values[t[:,None]+np.arange(1,13)]
    np.testing.assert_allclose(y*scale+mean,true,rtol=1e-8,atol=1e-9)
    assert np.isfinite(y).all() and np.isfinite(b).all()
    np.testing.assert_allclose(d['peak'],np.nanquantile(s.values[:day*split[0]],.9))
    peak=true>d['peak']
    rows=[]
    phases=np.array_split(np.arange(len(y)),4)
    def add(protocol,model,pred,seed=0):
        assert pred.shape==y.shape and np.isfinite(pred).all()
        delta=y-pred
        err=abs(delta)
        def proportion(z,truth):
            return 100*z.sum()*scale/truth.sum() if truth.sum()>1e-9 else np.nan
        r=dict(dataset=s.dataset,series=s.name,fold=i,protocol=protocol,model=model,seed=seed,
               windows=len(y),peak_points=peak.sum(),z_mae=err.mean(),z_rmse=np.sqrt((err**2).mean()),
               mae=err.mean()*scale,rmse=np.sqrt((err**2).mean())*scale,
               wape=proportion(err,true),under=proportion(np.maximum(0.,delta),true),
               peak_zmae=err[peak].mean() if peak.any() else np.nan,
               peak_under=proportion(np.maximum(0.,delta[peak]),true[peak]),
               negative_pct=100*((pred*scale+mean)<-1e-8).mean())
        for k,ix in enumerate(phases,1):
            r['quarter'+str(k)]=err[ix].mean()
        rows.append(r)
    add('warm','local',b)
    add('warm','yesterday',d['yesterday'])
    add('warm','rule',d['rule'])
    add('cold','rule',d['rule_cold'])
    for seed in SEEDS:
        for m in ('v9','single','no_tilt','no_level','no_change','select','select3','pooled'):
            add('warm',m,d[f'{m}_{seed}'],seed)
        for m in ('v9','single'):
            add('cold',m,d[f'{m}_cold_{seed}'],seed)
    choices=[dict(dataset=s.dataset,series=s.name,fold=i,seed=r,rule=str(d['rule_name']),
             select=str(d[f'select_name_{r}']),select3=str(d[f'select3_name_{r}'])) for r in SEEDS]
    if external:
        tree=OUT if day==48 else ROOT/'results/v4'
        with np.load(tree/'tree'/(name+'.npz')) as z:
            np.testing.assert_array_equal(t,z['origins'])
            raw=z['pred']
        add('raw','tree',raw)
        add('cold','tree',combine(t,y,b,raw,day))
        # Same fixed historical change readout as cold_audit.py.
        from models.transfer import historical
        w=make_windows(s.values,split,day)
        a=historical(w,day)[1][w.test]
        u,v=weights(t,y,b,raw,a,.5**(4/day))
        add('cold','tree_delta',b+u*(raw-b)+v*(a-b))
        with np.load(OUT/'saraf'/(name+'.npz')) as z:
            np.testing.assert_array_equal(t,z['t'])
            for seed in SEEDS:
                pred=z[str(seed)]
                log=z['trials']
                log=log[log[:,2]==seed]
                assert len(log)==2 and int(log[log[:,3].argmin(),0])==int(z['length'+str(seed)])
                add('raw','saraf',pred,seed)
                add('cold','saraf',combine(t,y,b,pred,day),seed)
    return rows,choices


def audit(runs,external):
    old=pd.read_csv(ROOT/'results/v10/runs.csv').query("group=='all'").copy()
    old['model']=old.model.replace({'val_choice':'rule','v5':'no_tilt'})
    idx=META+['protocol','model','seed']
    old=old.set_index(idx)
    a=runs[runs.dataset!='CGnew'].set_index(idx)
    keys=a.index.intersection(old.index)
    assert len(keys)==75*17, len(keys)
    cols=['z_mae','z_rmse','windows']
    np.testing.assert_allclose(a.loc[keys,cols],old.loc[keys,cols],rtol=2e-6,atol=1e-9)
    prev=pd.read_csv(ROOT/'results/review/select_one.csv').set_index(META+['seed'])
    sel=runs.query("model=='select' and dataset!='CGnew'").set_index(META+['seed'])
    np.testing.assert_allclose(sel.z_mae,prev.loc[sel.index].selected,rtol=1e-6)
    if external:
        tree=runs.query("model=='tree_delta' and dataset in ['Humas','MQPS','MicroSS']").set_index(META)
        ref=pd.read_csv(ROOT/'results/cold_audit/folds.csv').query("model=='tree_delta'").set_index(META)
        np.testing.assert_allclose(tree.z_mae,ref.loc[tree.index].z_mae,rtol=1e-6)


def contrasts(folds):
    rng=np.random.default_rng(20261213)
    res=[]
    for (ds,protocol),data in folds.groupby(['dataset','protocol']):
        if protocol=='raw':
            continue
        a=data[data.model=='v9'].set_index(META).sort_index()
        for name,g in data.groupby('model'):
            if name=='v9':
                continue
            b=g.set_index(META).sort_index()
            assert a.index.equals(b.index)
            row=dict(dataset=ds,protocol=protocol,reference=name,n=len(a),wins=(a.z_mae<b.z_mae).sum(),
                     ties=(a.z_mae==b.z_mae).sum(),median=100*(1-a.z_mae/b.z_mae.replace(0,np.nan)).median())
            for col in GAINS+[f'quarter{j}' for j in range(1,5)]:
                use=np.isfinite(a[col])&np.isfinite(b[col])
                x,y=a.loc[use,col].mean(),b.loc[use,col].mean()
                row[col]=100*(1-x/y) if y>0 else np.nan
            x,y=[z.z_mae.groupby(level='series').mean().to_numpy() for z in (a,b)]
            if len(x)>1:
                ix=rng.integers(len(x),size=(10000,len(x)))
                row['lo'],row['hi']=np.quantile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[.025,.975])
            res.append(row)
    return pd.DataFrame(res)


def main(external):
    tasks=list(jobs('all'))+list(cohort())
    assert len(tasks)==315
    records=[]
    decisions=[]
    for job in tasks:
        rows,choice=score_fold(job,external)
        records.extend(rows)
        decisions.extend(choice)
    runs=pd.DataFrame(records)
    sel=pd.DataFrame(decisions)
    assert not runs.duplicated(META+['protocol','model','seed']).any()
    audit(runs,external)
    cols=SCORES+['windows','peak_points']+[f'quarter{j}' for j in range(1,5)]
    folds=runs.groupby(META+['protocol','model'],as_index=False)[cols].mean()
    means=folds.groupby(['dataset','protocol','model'])[SCORES].mean().reset_index()
    pairs=contrasts(folds)
    save=OUT/('verified' if external else 'internal')
    save.mkdir(exist_ok=True)
    for name,d in [('runs',runs),('folds',folds),('means',means),('choices',sel),('pairs',pairs)]:
        d.to_csv(save/(name+'.csv'),index=False)
    print(pairs.query("dataset=='CGnew'").round(3).to_string(index=False))
    print('n test windows',folds.query("dataset=='CGnew' and protocol=='warm' and model=='v9'").windows.sum())


if __name__=='__main__':
    main('--internal' not in sys.argv)
