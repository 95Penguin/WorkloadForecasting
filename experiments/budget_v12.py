"""Repeat the sensitivity grid at 80 epochs and check original 32-epoch results.

No selection by test error. A separate validation replay compares 8 vs 16.
"""
from experiments.study_v12 import (np, pd, torch, training, candidate_grid, combine, jobs, CONFIG,
     probabilities, GRID, OUT, ProcessPoolExecutor, load_job, train_one, argparse)


def run(job):
    torch.set_num_threads(1)
    s,i,split,day=job
    w,b,_,_,_,_,cut,t,y=load_job(job,True)
    val=w.origins[w.validation]
    mid=val[len(val)//2]
    tune=w.validation&(w.origins+12<mid)
    fit=w.train|tune
    replay=(w.validation|w.test)&(w.origins>=mid)
    scale,n=training(w,day)[-2:]
    label=torch.as_tensor(w.target[fit],dtype=torch.float32)
    rows=[]
    for tag,(days,length) in GRID.items():
        x,v,paths,_=candidate_grid(w,day,days,length)
        xx=torch.as_tensor(x[fit],dtype=torch.float32)
        ok=torch.as_tensor(v[fit])
        pp=torch.as_tensor(paths[fit],dtype=torch.float32)
        for seed in CONFIG['seeds']:
            args=((xx,ok),pp,label,scale,n,int(tune.sum()),2,0.,seed)
            init=train_one(*args,32,CONFIG['patience'])
            long=init
            if len(init[2])==32 and 32-init[1]<CONFIG['patience']:
                long=train_one(*args,80,CONFIG['patience'])
                np.testing.assert_allclose(init[2],long[2][:32],rtol=1e-7)
            for budget,trial in [(32,init),(80,long)]:
                state,epoch,curve=trial
                prob=probabilities(state,2,x[replay],v[replay])
                forecast=combine(t,y,b,paths[replay],prob,day)[0]
                err=abs(forecast-y)
                rows.append(dict(dataset=s.dataset,series=s.name,fold=i,model=tag,seed=seed,budget=budget,
                                 best_epoch=epoch,epochs=len(curve),extended=long is not init,
                                 validation=err[:cut].mean(),test=err[cut:].mean()))
    return rows


def summarize(d):
    key=['dataset','series','fold','model','seed']
    assert len(d)==2250 and not d.duplicated(key+['budget']).any()
    original=pd.concat([pd.read_csv(p) for p in (OUT/'runs').glob('*.csv')])
    ref=original[(original.group=='all')&original.model.isin(GRID)].set_index(key).sort_index()
    a=d[d.budget==32].set_index(key).sort_index()
    assert a.index.equals(ref.index)
    np.testing.assert_allclose(a.test,ref.z_mae,rtol=1e-6)
    old=pd.read_csv(OUT.parent/'v5/validation_runs.csv',low_memory=False).query("model=='dual'").copy()
    old['seed']=old.seed.astype(int)
    old['model']='full'
    old=old.set_index(key).sort_index()
    # V5 records pre-tilt errors. Validate those and the V9 correction separately.
    from models.variants_v12 import predict
    torch.set_num_threads(1)
    rows_check=[]
    for job in jobs('all'):
        s,i,_,day=job
        _,b,x,valid,paths,cp,_,t,y=load_job(job,False)
        for seed in CONFIG['seeds']:
            p=probabilities(cp['models'][f'dual_{seed}'][0],2,x,valid)
            raw=predict(t,y,b,p,paths,day/4,'no_tilt')
            corrected=predict(t,y,b,p,paths,day/4)
            rows_check.append(dict(dataset=s.dataset,series=s.name,fold=i,model='full',seed=seed,
                                   v5=abs(raw-y).mean(),v9=abs(corrected-y).mean()))
    cross=pd.DataFrame(rows_check).set_index(key).sort_index()
    assert old.index.equals(cross.index)
    np.testing.assert_allclose(cross.v5,old.z_mae,rtol=1e-6)
    np.testing.assert_allclose(a.loc[cross.index,'validation'],cross.v9,rtol=1e-6)
    data=d.groupby(['dataset','series','fold','budget','model'])[['validation','test']].mean()
    rows=[]
    for stage in ['validation','test']:
        matrix=data[stage].unstack()
        for (ds,budget),g in matrix.groupby(level=['dataset','budget']):
            for col in list(GRID)[1:]:
                rows.append(dict(dataset=ds,budget=budget,stage=stage,model=col,folds=len(g),
                  gain_vs_default=100*(1-g[col].mean()/g.full.mean()),wins=(g[col]<g.full).sum()))
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        out=[]
        for i,rows in enumerate(pool.map(run,jobs('all')),1):
            out.extend(rows)
            print(i,flush=True)
    d=pd.DataFrame(out)
    d.to_csv(OUT/'budget_runs.csv',index=False)
    p=summarize(d)
    p.to_csv(OUT/'budget_pairs.csv',index=False)
    print(p.pivot(index=['stage','budget','model'],columns='dataset',values='gain_vs_default').round(3))
