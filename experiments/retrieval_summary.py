"""Aggregate seeds within a fold and compare exactly the same fold keys."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from experiments.retrieval import OUT,ROOT,CONFIG

INDEX=['dataset','series','fold']
ORDER=['MQPS','Humas','MicroSS','ChronoGraph','ChronoGraph30']
NAMES={'shape':'V4 去水平匹配','raw':'原始值匹配','fixed':'水平用原始值、增量用形态',
       'shared':'单系数','separate':'双系数','single':'神经单头','single_rank':'单头＋排序监督',
       'dual':'神经双头','dual_rank':'双头＋排序监督'}
PAIRS=[('dual',m) for m in ('single','separate','shape','raw','fixed')]+[
       ('dual_rank','dual'),('single_rank','single'),('dual_rank','single_rank'),
       ('single','separate'),('dual_rank','separate')]


def aggregate(part):
    files=sorted((OUT/part).glob('*.csv'))
    if len(files)!=75:
        raise ValueError(f'{part}: {len(files)} of 75 complete')
    data=pd.concat([pd.read_csv(f,dtype={'seed':str}) for f in files],ignore_index=True)
    assert set(data.model)==set(NAMES)
    assert not data.duplicated(INDEX+['model','seed']).any()
    assert data.groupby(INDEX).windows.nunique().eq(1).all()
    assert data.groupby(INDEX).model.nunique().eq(len(NAMES)).all()
    for name,group in data.groupby('model'):
        expected=set(map(str,CONFIG['seeds'])) if name in CONFIG['models'] else {'fixed'}
        assert group.groupby(INDEX).seed.apply(set).eq(expected).all()
    folds=data.groupby(INDEX+['model'],as_index=False).mean(numeric_only=True)
    matrix=folds.pivot(index=INDEX,columns='model',values='z_mae')
    if part=='validation':
        old=pd.read_csv(ROOT/'research/retrieval/folds.csv').set_index(INDEX)
        for a,b in [('shape','v4'),('raw','raw'),('separate','fit_separate'),
                    ('shared','fit_shared'),('fixed','by_use')]:
            np.testing.assert_allclose(matrix[a],old.loc[matrix.index,b],atol=1e-9)
    else:
        old=pd.read_csv(OUT.parent/'v4/folds.csv')
        old=old[old.group=='all'].pivot(index=INDEX,columns='model',values='z_mae')
        for a,b in [('shape','transfer.joint'),('raw','transfer.raw7')]:
            np.testing.assert_allclose(matrix[a],old.loc[matrix.index,b],atol=1e-9)
        matrix['old5']=old['v3.fallback']
        matrix['v3_raft']=old['v3.raft']
    assert matrix.shape[0]==75 and np.isfinite(matrix).all().all()
    summary=folds.groupby(['dataset','model']).mean(numeric_only=True).drop(columns=['fold','windows'])
    summary['windows']=folds.groupby(['dataset','model']).windows.sum().astype(int)
    summary['seed_std']=data.groupby(['dataset','model','seed']).z_mae.mean().groupby(level=[0,1]).std()
    rows=[]
    pairs=PAIRS+([('dual','old5'),('dual','v3_raft')] if part=='test' else [])
    for name,a in matrix.groupby(level=0):
        for left,right in pairs:
            delta=100*(1-a[left]/a[right])
            rows.append(dict(dataset=name,model=left,reference=right,gain=100*(1-a[left].mean()/a[right].mean()),
                             median=delta.median(),wins=int((delta>0).sum()),folds=len(a)))
    paired=pd.DataFrame(rows)
    for key,table in [('runs',data),('folds',folds),('summary',summary.reset_index()),('pairs',paired)]:
        table.to_csv(OUT/f'{part}_{key}.csv',index=False)
    print(part,len(data),'runs',summary.loc[(slice(None),'dual'),'windows'].sum(),'windows')
    print(matrix.groupby(level=0).mean().loc[ORDER].T.round(6).to_string())
    print(paired[paired.reference.isin(['single','separate','dual','old5'])].round(3).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['validation','test'])
    aggregate(parser.parse_args().part)
