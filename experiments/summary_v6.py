"""Paired comparison against the original V5 checkpoints. No best-of-test selection."""
import argparse
import numpy as np
import pandas as pd
from experiments.encode_v6 import CFG,OUT,ROOT

ID=['dataset','series','fold']
GROUPS=('ablate','cnn','gain')
ORDER=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
MODELS=sum([CFG[g] for g in GROUPS],[])


def summarize(stage):
    rows=[]
    for group in GROUPS:
        files=sorted((OUT/group/stage).glob('*.csv'))
        if len(files)!=75:
            raise ValueError(f'{group}: {len(files)} of 75 files')
        rows.extend(pd.read_csv(f) for f in files)
    data=pd.concat(rows,ignore_index=True)
    if data.duplicated(ID+['model','seed']).any():
        raise ValueError('Duplicated run')
    assert set(data.model)==set(MODELS)
    assert data.groupby(ID).model.nunique().eq(len(MODELS)).all()
    assert data.groupby(ID+['model']).seed.apply(set).eq(set(CFG['seeds'])).all()
    assert data.groupby(ID).windows.nunique().eq(1).all()
    assert np.isfinite(data.z_mae).all()
    old=pd.read_csv(ROOT/f'results/v5/{stage}_runs.csv')
    old=old[old.model=='dual'].copy()
    old.seed=old.seed.astype(int)
    def order(d):
        return d.set_index(ID+['seed']).sort_index()
    base=order(data[data.model=='baseline'])
    target=order(old)
    assert base.index.equals(target.index)
    for metric in ['z_mae','mae','rmse','wape','windows','best_epoch','epochs']:
        np.testing.assert_allclose(base[metric],target[metric],rtol=1e-6,atol=1e-9)
    folds=data.groupby(ID+['model']).mean(numeric_only=True).drop(columns='seed').reset_index()
    summary=folds.groupby(['dataset','model']).mean(numeric_only=True).drop(columns=['windows','fold'])
    summary['seed_sd']=data.groupby(['dataset','model','seed']).z_mae.mean().groupby(level=[0,1]).std()
    summary['windows']=folds.groupby(['dataset','model']).windows.sum().astype(int)
    scores=folds.pivot(index=ID,columns='model',values='z_mae')
    pairs=[(name,'baseline') for name in MODELS[1:]]+[
        ('siamese_plus','siamese'),('split_plus','split'),('split_plus','siamese_plus'),
        ('split','siamese'),('split_plus_gain','split_plus')]
    records=[]
    for ds,group in scores.groupby(level=0):
        for model,ref in pairs:
            a,b=group[model],group[ref]
            records.append(dict(dataset=ds,model=model,reference=ref,
                gain=100*(1-a.mean()/b.mean()),median=100*(1-a/b).median(),
                wins=int((a<b).sum()),folds=len(a)))
    paired=pd.DataFrame(records)
    for name,df in [('runs',data),('folds',folds),('summary',summary.reset_index()),('pairs',paired)]:
        df.to_csv(OUT/f'{stage}_{name}.csv',index=False)
    print(stage,len(data),'runs. Matched V5 control on all folds and seeds.')
    print(paired[paired.reference=='baseline'].pivot(index='model',columns='dataset',values='gain')
          .loc[MODELS[1:],ORDER].round(3).to_string())
    print('Folds won across datasets')
    print(paired.groupby(['model','reference']).wins.sum().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['validation','test'])
    summarize(p.parse_args().stage)
