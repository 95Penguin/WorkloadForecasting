"""Probe scale transfer in the second half of validation with frozen V5 rankings."""
from experiments.retrieval_controls import prepare,jobs,CONFIG,torch,np,pd,Ranker,weights
from pathlib import Path


def main():
    dst=Path(__file__).resolve().parents[1]/'results'/'cold_audit'
    dst.mkdir(parents=True,exist_ok=True)
    keys=['dataset','series','fold']
    rows=[]
    torch.set_num_threads(1)
    for job in jobs('all'):
        s,i,split,day=job
        w,b,(x,mask,paths),cp,cut,keep=prepare(job)
        t,y=w.origins[keep][:cut],w.target[keep][:cut]
        assert t[-1]+12<day*split[1]
        base,x,mask,paths=b[:cut],x[:cut],mask[:cut],paths[:cut]
        now=w.recent[keep][:cut,:3].mean(1)
        hist=w.filled[np.maximum(t[:,None,None]-day*np.arange(1,8)[None,:,None]-np.arange(3),0)].mean(-1)
        eps=max(.01*w.mean,1e-8)
        past=hist*w.scale+w.mean
        cur=now[:,None]*w.scale+w.mean
        q=np.clip((cur+eps)/(past+eps),.5,2.)
        q[(past<=eps)|(cur<=eps)|(~mask)]=1.
        conflict=np.where(mask,x[:,:,0],np.inf).argmin(1)!=np.where(mask,x[:,:,1],np.inf).argmin(1)
        for seed in CONFIG['seeds']:
            for name in ('single','dual'):
                net=Ranker(CONFIG['models'][name][0])
                net.load_state_dict(cp['models'][f'{name}_{seed}'][0])
                with torch.no_grad():
                    p=net(torch.tensor(x,dtype=torch.float32),torch.tensor(mask)).exp().numpy()
                f,a=np.einsum('ntd,ntdh->tnh',p,paths)
                for power in ([0] if name=='single' else [0,.5,1]):
                    delta=paths[:,1]-now[:,None,None]
                    g=a if not power else now[:,None]+np.einsum('nd,ndh->nh',p[:,1]*q**power,delta)
                    u,v=weights(t,y,base,f,g,.5**(4/day))
                    e=np.abs(base+u*(f-base)+v*(g-base)-y)
                    assert np.isfinite(e).all()
                    rows.append(dict(dataset=s.dataset,series=s.name,fold=i,model=name if not power else str(power),seed=seed,
                        z_mae=e.mean(),near=e[:,:4].mean(),far=e[:,8:].mean(),conflict_share=conflict.mean(),
                        conflict=e[conflict].mean() if conflict.any() else np.nan,agree=e[~conflict].mean() if not conflict.all() else np.nan))
    runs=pd.DataFrame(rows)
    folds=runs.groupby(keys+['model']).mean().drop(columns='seed')
    old=pd.read_csv(dst.parent/'v5/validation_folds.csv').query("model in ['dual','single']").set_index(keys+['model']).sort_index()
    np.testing.assert_allclose(folds.loc[old.index,'z_mae'],old.z_mae,rtol=1e-6)
    runs.to_csv(dst/'validation_runs.csv',index=False)
    for ds,d in folds.groupby(level=0):
        z=d.z_mae.unstack()
        print(ds,len(z), (100*(1-z.mean()/z.dual.mean())).round(3).to_dict(),z.lt(z.dual,axis=0).sum().to_dict())
        m=d.groupby('model').mean()
        print('dual vs single',(100*(1-m.loc['dual']/m.loc['single'])).round(3).to_dict(),m.loc['dual','conflict_share'])


if __name__=='__main__':
    main()
