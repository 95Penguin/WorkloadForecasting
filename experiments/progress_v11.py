"""Build a strictly paired, explicitly provisional snapshot of the V11 job."""
from evaluate import validate_trial, CONFIG
from train import CACHE
from utils.protocol import ROOT, jobs, OUT
from models.selection import combine
from utils.windows import make_windows
import numpy as np
import pandas as pd


def interim():
    d=ROOT/'results/v11'
    v9=pd.read_csv(d/'existing/runs.csv').query("model=='v9' and group=='all' and protocol=='cold'")
    rows=[]
    status=[]
    for s,i,split,day in jobs('core'):
        name=f'{s.dataset}_{s.name}_{i}'
        w=make_windows(s.values,split,day)
        t,y=w.origins[w.test],w.target[w.test]
        with np.load(OUT/'compact'/(name+'.npz')) as z:
            np.testing.assert_array_equal(z['origins'],t)
            b=z['local']
        can=[]
        for seed in CONFIG['seeds']:
            row=dict(dataset=s.dataset,series=s.name,fold=i,seed=seed)
            for m in ('patch','kae'):
                f=CACHE/f'{name}_{m}_{seed}.npz'
                if f.exists():
                    with np.load(f) as z:
                        validate_trial(z,m,seed,t)
                        row[m]=abs(combine(t,y,b,z['pred'],day)-y).mean()
            status.append(row.copy())
            if 'kae' in row and 'patch' in row:
                r=v9[(v9.dataset==s.dataset)&(v9.series==s.name)&(v9.fold==i)&(v9.seed==seed)]
                assert len(r)==1 and r.windows.iloc[0]==len(t)
                can.append(dict(**row,v9=r.z_mae.iloc[0]))
        if len(can)==len(CONFIG['seeds']):
            rows.extend(can)
    status=pd.DataFrame(status)
    print('Validated files',status[['kae','patch']].count().to_dict())
    z=pd.DataFrame(rows)
    if len(z):
        g=z.groupby(['dataset','series','fold'])[['kae','patch','v9']].mean()
        print(g.round(6).to_string())
        print(g.groupby(level='dataset').mean().round(6))
        g.to_csv(d/'partial_paired.csv')
    status.to_csv(d/'progress.csv',index=False)


if __name__=='__main__':
    interim()
