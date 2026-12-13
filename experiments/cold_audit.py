"""From repo root run .venv/bin/python -m experiments.cold_audit. Requires V4/V5 caches."""
from experiments.retrieval_controls import prepare,jobs,CONFIG,torch,np,pd,Ranker,weights,combine
from models.transfer import historical
from pathlib import Path



def main():
    dst=Path(__file__).resolve().parents[1]/'results'/'cold_audit'
    dst.mkdir(parents=True,exist_ok=True)
    v4=dst.parent/'v4'
    keys=['dataset','series','fold']
    ref=pd.read_csv(v4/'folds.csv').query("group=='all'").set_index(keys+['model'])
    rows=[]
    torch.set_num_threads(1)
    for job in jobs('core'):
        s,i,_,day=job
        key=(s.dataset,s.name,i)
        tag='_'.join(map(str,key))
        w,b,(x,mask,paths),cp,cut,keep=prepare(job)
        t,y=w.origins[w.test],w.target[w.test]
        np.testing.assert_array_equal(t,w.origins[keep][cut:])
        def get(p,k='pred'):
            with np.load(v4/(p+'.npz')) as z:
                np.testing.assert_array_equal(t,z['origins'])
                return z[k]
        base=get('compact/'+tag,'local')
        np.testing.assert_allclose(b[cut:],base,atol=1e-8)
        def mix(f,g):
            u,v=weights(t,y,base,f,g,.5**(4/day))
            return base+u*(f-base)+v*(g-base)
        tree=get('tree/'+tag)
        f,a=[j[w.test] for j in historical(w,day)]
        for seed in CONFIG['seeds']:
            def net(name):
                return get(f'neural/{tag}_{name}_{seed}')
            preds={'joint':mix(f,a),'tree7':combine(t,y,base,tree,day),'tree_delta':mix(tree,a),
                   'tree_raft':mix(tree,net('raft'))}
            for name in ('linear','nlinear','dlinear','lstm','cycle','raft'):
                preds[name]=combine(t,y,base,net(name),day)
            for name in ('dual','single'):
                ranker=Ranker(CONFIG['models'][name][0])
                ranker.load_state_dict(cp['models'][f'{name}_{seed}'][0])
                with torch.no_grad():
                    p=ranker(torch.tensor(x[cut:],dtype=torch.float32),torch.tensor(mask[cut:])).exp().numpy()
                preds[name]=mix(*np.einsum('ntd,ntdh->tnh',p,paths[cut:]))
            for name,pred in preds.items():
                e=pred-y
                assert np.isfinite(e).all()
                rows.append(dict(zip(keys,key),model=name,seed=seed,z_mae=np.abs(e).mean(),
                             z_rmse=np.sqrt((e**2).mean()),mae=np.abs(e).mean()*w.scale,rmse=np.sqrt((e**2).mean())*w.scale,
                             wape=100*np.abs(e).sum()*w.scale/np.abs(y*w.scale+w.mean).sum(),
                             **{k:np.abs(r).mean() for k,r in zip(['near','mid','far'],np.split(e,3,axis=1))}))
    runs=pd.DataFrame(rows)
    folds=runs.groupby(keys+['model']).mean().drop(columns='seed')
    assert len(folds)==25*12
    for k,r in folds.iterrows():
        if k[-1] not in ('dual','single','tree_raft','tree_delta'):
            np.testing.assert_allclose(r[['z_mae','z_rmse']].values,ref.loc[k[:-1]+('cold.'+k[-1],),['z_mae','z_rmse']].astype(float).values,rtol=1e-6)
    runs.to_csv(dst/'runs.csv',index=False)
    folds.to_csv(dst/'folds.csv')
    means=folds.groupby(level=[0,3]).mean()
    means.to_csv(dst/'means.csv')
    for ds,g in folds.groupby(level=0):
        m=means.loc[ds].copy()
        z=g.z_mae.unstack('model')
        m['wins']=(z.gt(z.dual,axis=0)).sum()
        m['gain']=100*(1-m.z_mae.dual/m.z_mae)
        m['gain_rmse']=100*(1-m.z_rmse.dual/m.z_rmse)
        print(ds,m[['z_mae','wins','gain','gain_rmse']].sort_values('z_mae').round(6))


if __name__=='__main__':
    main()
