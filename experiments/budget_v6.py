"""Matched 80-epoch sensitivity. Reuse early stops, replay unfinished runs from seed."""
from concurrent.futures import ProcessPoolExecutor
from experiments.encode_v6 import CFG,OUT,digest,jobs,score,candidates,historical,forecast,train_one,Ranker,make_windows
from models.siamese_v6 import build,make_input,fit,gain_proxy
import numpy as np
import pandas as pd
import torch

LONG={**CFG,'epochs':80}
GROUPS=('ablate','cnn','gain')
DEST=OUT/'budget80'


def run(job):
    s,i,split,day=job
    torch.set_num_threads(1)
    key=f'{s.dataset}_{s.name}_{i}'
    w=make_windows(s.values,split,day)
    val=w.origins[w.validation]
    start=len(val)//2
    cut=len(val)-start
    tune=w.validation & (w.origins+w.target.shape[1]<val[start])
    n,nv=int(w.train.sum()),int(tune.sum())
    active=(w.validation & (w.origins>=val[start]))|w.test
    base=forecast(w,tune,[w.history[:,-24:]])[0][start:]
    t,y=w.origins[active],w.target[active]
    x,mask,path,_=candidates(w,day)
    use=w.train|tune|active
    xs=torch.tensor(x[use],dtype=torch.float32)
    ok=torch.tensor(mask[use])
    paths=torch.tensor(path[use],dtype=torch.float32)
    label=torch.tensor(w.target[w.train|tune],dtype=torch.float32)
    norm=[]
    for kind in ('raw','shape'):
        ref=np.stack(historical(w,day,mode=kind),axis=1)
        norm.append(np.abs(ref[w.train]-w.target[w.train,None,:]).mean((0,2)))
    norm=torch.tensor(np.maximum(np.mean(norm,0),1e-6),dtype=torch.float32)
    raw=make_input(w,day,use)
    refs={}
    rows=[]
    aux=None
    for g in GROUPS:
        cp=torch.load(OUT/g/'checkpoints'/f'{key}.pt',weights_only=True,map_location='cpu')
        assert cp['version']==digest(g,s,split,day)
        for name in CFG[g]:
            hand=xs
            if name.startswith('drop_'):
                hand=xs.clone()
                hand[:,:,CFG['ablate'].index(name)-1]=0
            for seed in CFG['seeds']:
                tag=f'{name}_{seed}'
                state,ep,trace,_=cp['models'][tag]
                old=trace
                extend=len(trace)==CFG['epochs'] and len(trace)-ep<CFG['patience']
                if extend:
                    if g=='ablate':
                        result=train_one((hand,ok),paths,label,norm,n,nv,2,0.,seed,LONG['epochs'],LONG['patience'])
                    else:
                        if g=='gain' and aux is None:
                            aux=gain_proxy(w,day)
                        result=fit(name,raw,xs,ok,paths,label,norm,n,nv,seed,LONG,aux if g=='gain' else None)
                    state,ep,trace=result
                    np.testing.assert_allclose(trace[:len(old)],old,rtol=1e-6,atol=1e-8)
                    refs[tag]=result
                net=Ranker(2) if g=='ablate' else build(name)
                net.load_state_dict(state)
                net.eval()
                idx=slice(n+nv,None)
                with torch.no_grad():
                    p=(net(hand[idx],ok[idx]) if g=='ablate' or name=='baseline_gain'
                       else net(raw[idx],hand[idx],ok[idx])).exp().numpy()
                pred=np.einsum('ntd,ntdh->tnh',p,path[active])
                info=dict(dataset=s.dataset,series=s.name,fold=i,seed=seed,model=name,
                          epochs=len(trace),best_epoch=ep,extended=extend)
                # Test labels enter only the fixed chronological evaluation, after training.
                row=score(w,day,base,t,y,pred,path[active],mask[active],p,cut,info)
                row['validation_z_mae']=score(w,day,base[:cut],t[:cut],y[:cut],pred[:,:cut],
                    path[active][:cut],mask[active][:cut],p[:cut],0,{})['z_mae']
                rows.append(row)
    torch.save(refs,DEST/'checkpoints'/f'{key}.pt')
    pd.DataFrame(rows).to_csv(DEST/'folds'/f'{key}.csv',index=False)
    return key


if __name__=='__main__':
    for folder in ['folds','checkpoints']:
        (DEST/folder).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(run,jobs('all')):
            print(key,flush=True)
    records=pd.concat([pd.read_csv(f) for f in sorted((DEST/'folds').glob('*.csv'))],ignore_index=True)
    assert len(records)==2700
    keys=['dataset','series','fold','model','seed']
    original=pd.read_csv(OUT/'test_runs.csv').set_index(keys)
    current=records.set_index(keys)
    assert current.index.is_unique and original.index.difference(current.index).empty
    kept=current[~current.extended]
    np.testing.assert_allclose(kept.z_mae,original.loc[kept.index].z_mae,rtol=1e-6)
    records.to_csv(DEST/'runs.csv',index=False)
    table=records.groupby(keys[:-1])['z_mae'].mean().unstack()
    table.to_csv(DEST/'fold_errors.csv')
    avg=table.groupby(level=0).mean()
    print((100*(1-avg.div(avg.baseline,axis=0))).T.round(3).to_string())
