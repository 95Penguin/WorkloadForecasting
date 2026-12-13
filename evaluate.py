"""Verify every fold against recorded origins before aggregating test errors."""
import argparse
import json
import numpy as np
import pandas as pd

from models.selection import combine
from train import CONFIG, VERSION
from utils.protocol import OUT, jobs
from utils.windows import make_windows
from utils.metrics import evaluate

CORE = ['linear','nlinear','dlinear','cycle','raft','lstm']
PILOT = ['kae','patch']
KEYS = ['dataset','series','fold']
METRICS = ['z_mae','z_rmse','mae','rmse','mase','wape_pct','mape_pct','under_pct']


def validate_trial(z, name, seed, origins):
    np.testing.assert_array_equal(z['origins'],origins)
    assert str(z['model'])==name and int(z['seed'])==seed and str(z['version'])==VERSION
    trials=json.loads(str(z['trials']))
    assert [t['config'] for t in trials]==CONFIG['grid'][name]
    assert trials[int(z['selected'])]['val']==min(t['val'] for t in trials)
    for t in trials:
        assert len(t['history'])==t['epochs']<=CONFIG['epochs']
        assert t['best_epoch']==1+int(np.argmin(t['history']))
        assert min(t['history'])==t['val']
    return trials


def main(args):
    items, runs, selections, weights, trees = [],[],[],[],[]
    pilots={(s.dataset,s.name,i) for s,i,_,_ in jobs('pilot')}
    old=pd.read_csv(OUT.parent/'v3/metrics.csv')
    old=old[(old.group=='all') & (old.model=='fallback')].set_index(KEYS)
    for s,i,split,day in jobs('all'):
        record=(s.dataset,s.name,i)
        key='_'.join(map(str,record))
        info=dict(zip(KEYS,record))
        w=make_windows(s.values,split,day)
        origins=w.origins[w.test]
        actual=w.target[w.test]
        score=evaluate(w,s,split,day)
        def add(name,pred,seed='fixed'):
            for row in score(pred):
                items.append(dict(**info,model=name,seed=seed,**row))
        for part in ('compact','references','transfer'):
            with np.load(OUT/part/(key+'.npz')) as z:
                np.testing.assert_array_equal(z['origins'],origins)
                for name in z['names']:
                    add(part+'.'+name,z[name])
                if part=='compact':
                    local=z['local']
                elif part=='references':
                    assert z['options'][z['scores'].argmin()]==z['choice']
                    np.testing.assert_array_equal(z['selected'],z[str(z['choice'])])
                    selections.append(dict(**info,choice=str(z['choice']),**dict(zip(z['options'],z['scores']))))
                else:
                    np.testing.assert_allclose(z['weights'].sum(2),1.,atol=1e-10)
                    weights.append(dict(**info,**dict(zip(('local','absolute','aligned'),z['weights'].mean((0,1))))))
        # Rerun scoring of the legacy model. Refuse mismatched test masks or cached values.
        with np.load(OUT.parent/'v3/cache'/(key+'_mechanisms.npz')) as z:
            np.testing.assert_array_equal(z['origins'],w.origins[w.validation|w.test])
            np.testing.assert_allclose(next(score(z['fallback']))['z_mae'],old.loc[record,'z_mae'],rtol=1e-7)
            for k in ('fallback','hedge','compact'):
                add('v3.'+k,z[k])
        add('persistence',np.repeat(w.history[w.test,-1:],actual.shape[1],axis=1))
        # Keep v3 retrieval and tree controls separate from the extended settings.
        for part, names in [('tree',['lightgbm']),('retrieval',['knn','dtw_knn','raft_42','raft_7','raft_2026'])]:
            with np.load(OUT.parent/'v3/cache'/f'{key}_{part}.npz') as z:
                np.testing.assert_array_equal(z['origins'],w.origins[w.validation|w.test])
                for name in names:
                    if name.startswith('raft_'):
                        add('v3.raft',z[name][-len(origins):],int(name.split('_')[1]))
                    else:
                        add('v3.'+name,z[name][-len(origins):])
        if day!=288:
            continue
        # Same online rule with equal initialization for all predictors.
        # No V4 validation predictions are available for neural candidates.
        def online(name,pred,seed='fixed'):
            add('cold.'+name,combine(origins,actual,local,pred,day),seed)
        from models.transfer import historical
        abs_path,aligned=historical(w,day)
        online('aligned',aligned[w.test])
        from models.transfer import weights as solve
        u,v=solve(origins,actual,local,abs_path[w.test],aligned[w.test],.5**(4/day))
        add('cold.joint',local+u*(abs_path[w.test]-local)+v*(aligned[w.test]-local))
        with np.load(OUT/'tree'/(key+'.npz')) as z:
            np.testing.assert_array_equal(z['origins'],origins)
            for h,(j,l7,l15,n7,n15) in enumerate(z['log'],1):
                assert int(j)==np.argmin([l7,l15])
                trees.append(dict(**info,lead=h,leaves=[7,15][int(j)],
                                  val7=l7,val15=l15,rounds7=int(n7),rounds15=int(n15)))
            add('tree7',z['pred'])
            online('tree7',z['pred'])
        for model in CORE + (PILOT if record in pilots else []):
            seeds=[42] if model in PILOT else CONFIG['seeds']
            if args.quick and model=='lstm' and record not in pilots:
                continue
            if args.quick and model=='lstm':
                seeds=[42]
            for seed in seeds:
                path=OUT/'neural'/f'{key}_{model}_{seed}.npz'
                with np.load(path) as z:
                    trials=validate_trial(z,model,seed,origins)
                    for j,t in enumerate(trials):
                        runs.append(dict(**info,model=model,seed=seed,selected=j==int(z['selected']),
                                         config=json.dumps(t['config']),epoch_limit=CONFIG['epochs'],
                                         **{k:t[k] for k in ['best_epoch','epochs','params','val','seconds']}))
                    add('net.'+model,z['pred'],seed)
                    online(model,z['pred'],seed)
    data=pd.DataFrame(items)
    if data.duplicated(KEYS+['model','seed','group']).any():
        raise ValueError('Duplicate metric')
    folds=data.groupby(KEYS+['model','group'],as_index=False).agg(
        **{k:(k,'mean') for k in METRICS},seeds=('seed','size'),windows=('windows','first'))
    summary=folds.groupby(['dataset','model','group'],as_index=False).agg(
        **{k:(k,'mean') for k in METRICS},folds=('fold','size'),seeds=('seeds','min'),windows=('windows','sum'))
    seed_mean=data.groupby(['dataset','model','group','seed']).z_mae.mean()
    summary=summary.merge(seed_mean.groupby(level=[0,1,2]).std().rename('seed_std').reset_index())
    overall=folds[folds.group=='all'].pivot(index=KEYS,columns='model',values='z_mae')
    changes=[]
    for ds,panel in overall.groupby(level=0):
        for method in ['transfer.joint','compact.conditional','references.selected','cold.joint']:
            for model in panel:
                if method==model:
                    continue
                pair=panel[[method,model]].dropna()
                if pair.empty:
                    continue
                current,base=pair[method],pair[model]
                changes.append(dict(dataset=ds,method=method,reference=model,
                    folds=len(pair),wins=int((current<base).sum()),mean=current.mean(),
                    reference_mean=base.mean(),gain_pct=100*(1-current.mean()/base.mean()),
                    median_gain_pct=(100*(1-current/base)).median()))
    dest=OUT/'preview' if args.quick else OUT
    dest.mkdir(exist_ok=True)
    for name,df in [('metrics',data),('folds',folds),('summary',summary),('training',pd.DataFrame(runs)),
                    ('pairs',pd.DataFrame(changes)),('weights',pd.DataFrame(weights)),
                    ('choices',pd.DataFrame(selections)),('tree_trials',pd.DataFrame(trees))]:
        tmp=dest/(name+'.tmp')
        df.to_csv(tmp,index=False)
        tmp.replace(dest/(name+'.csv'))
    print(len(overall),'folds,',len(runs),'trials')
    print(overall.groupby(level=0).mean().T.round(6).to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true',help='Use only the LSTM pilot. Write preview/ separately.')
    main(parser.parse_args())
