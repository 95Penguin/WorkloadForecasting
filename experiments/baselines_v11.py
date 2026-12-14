"""Strict paired evaluation for 25 development folds or a separately labeled pilot."""
import argparse
import numpy as np
import pandas as pd
from evaluate import validate_trial, CORE, PILOT
from train import CONFIG, CACHE
from utils.metrics import evaluate
from utils.protocol import ROOT, jobs, OUT
from utils.windows import make_windows
from models.selection import combine


def main(scope):
    folder=ROOT/'results/v11'/scope
    folder.mkdir(parents=True,exist_ok=True)
    pilot=scope=='pilot'
    seeds=[42] if pilot else CONFIG['seeds']
    models=CORE if scope=='existing' else CORE+PILOT
    tasks=list(jobs('pilot' if pilot else 'core'))
    missing=[f'{s.dataset}_{s.name}_{i}_{model}_{seed}.npz' for s,i,_,_ in tasks
             for seed in seeds for model in models
             if not (CACHE/f'{s.dataset}_{s.name}_{i}_{model}_{seed}.npz').is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing trials. No partial results. First: {missing[0]}')
    rows,training=[],[]
    v10=pd.read_csv(ROOT/'results/v10/runs.csv')
    for s,i,split,day in tasks:
        key=f'{s.dataset}_{s.name}_{i}'
        info=dict(dataset=s.dataset,series=s.name,fold=i)
        w=make_windows(s.values,split,day)
        t=w.origins[w.test]
        y=w.target[w.test]
        score=evaluate(w,s,split,day)
        def add(model,seed,pred):
            for protocol,forecast in [('raw',pred),('cold',combine(t,y,local,pred,day))]:
                for metric in score(forecast):
                    if metric['group'] in ('all','future_peak','high_shift','stable','volatile'):
                        rows.append(dict(**info,model=model,seed=seed,protocol=protocol,**metric))
        with np.load(OUT/'compact'/(key+'.npz')) as z:
            np.testing.assert_array_equal(t,z['origins'])
            local=z['local']
        with np.load(OUT/'tree'/(key+'.npz')) as z:
            np.testing.assert_array_equal(t,z['origins'])
            add('tree7',0,z['pred'])
        for model in models:
            for seed in seeds:
                with np.load(CACHE/f'{key}_{model}_{seed}.npz') as z:
                    trials=validate_trial(z,model,seed,t)
                    for j,trial in enumerate(trials):
                        training.append(dict(**info,model=model,seed=seed,selected=j==int(z['selected']),
                            **{k:trial[k] for k in ['best_epoch','epochs','params','val','seconds']}))
                    add(model,seed,z['pred'])
        use=v10[(v10.dataset==s.dataset)&(v10.series==s.name)&(v10.fold==i)&
                (v10.protocol=='cold')&(v10.model.isin(['v9','single']))&(v10.seed.isin(seeds))]
        assert len(use)==len(seeds)*10 and (use.query("group=='all'").windows==len(t)).all()
        rows.extend(use.to_dict('records'))
    d=pd.DataFrame(rows)
    k=['dataset','series','fold','protocol','model','group']
    assert not d.duplicated(k+['seed']).any()
    assert d.groupby(['dataset','series','fold','group']).points.nunique().eq(1).all()
    assert len(tasks)==(3 if pilot else 25)
    metrics=['z_mae','z_rmse','mae','rmse','wape_pct','under_pct']
    folds=d.groupby(k)[metrics].mean().reset_index()
    summary=folds.groupby(['dataset','protocol','model','group'])[metrics].mean().reset_index()
    summary['folds']=folds.groupby(['dataset','protocol','model','group']).z_mae.count().values
    ref=pd.read_csv(OUT/'metrics.csv')
    for name in models+['tree7']:
        a=d.query("group=='all' and protocol=='cold' and model==@name").copy()
        b=ref[(ref.model=='cold.'+name)&(ref.group=='all')].copy()
        key=['dataset','series','fold','seed']
        for table in (a,b):
            table['seed']=table.seed.astype(str).replace('fixed','0').astype(int)
        a=a.set_index(key)
        b=b.set_index(key)
        overlap=a.index.intersection(b.index)
        assert len(overlap)==(3 if pilot or name in PILOT else len(a))
        np.testing.assert_allclose(a.loc[overlap,metrics],b.loc[overlap,metrics],rtol=2e-6,atol=1e-9)
    for name,table in [('runs',d),('folds',folds),('summary',summary),('training',pd.DataFrame(training))]:
        table.to_csv(folder/(name+'.csv'),index=False)
    print(scope,len(tasks),'folds',seeds)
    print(summary.query("protocol=='cold' and group=='all'").pivot(index='model',columns='dataset',values='z_mae').round(6))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scope',choices=['existing','pilot','full'],required=True)
    main(parser.parse_args().scope)
