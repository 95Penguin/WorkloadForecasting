"""Generate strategy pairs, without inspecting scores on the later time blocks."""
from experiments.holdout_v13 import cohort, jobs, key, OUT as OLD, ROOT
from experiments.extend_v15 import FILE
from experiments.main_v13 import (np, torch, setup, training, candidates, bank, train_one,
    CONFIG, probabilities, combine, predict, train_pool, pair)
from models.consistency import read_refs
from models.calibration import matured
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse

OUT = ROOT/'results/v15'
SEEDS = CONFIG['seeds']


def run(task):
    job,values=task
    name=key(job)
    torch.set_num_threads(1)
    s,i,split,day=job
    destination=OUT/'cache'/f'{name}.npz'
    if destination.exists():
        return name+' cached'
    if values is not None:
        np.testing.assert_allclose(values[:4800],s.values,rtol=1e-12,atol=1e-12)
        values[:4800]=s.values
        s=replace(s,values=values)
        split=(60,80,168)
    w,t,y,cut,b=setup((s,i,split,day))
    data=training(w,day)
    xx,m,pp,target,scale,n=data
    _,_,_,scales=candidates(w,day)
    # Omit forecasts crossing the old evaluation boundaries. Drop the gap and its
    # 7-day history. Time decay still uses elapsed clock time, not row count.
    if values is not None:
        keep=(t+12<4800)|((t>=4800)&(t+12<120*48))|((t>=132*48)&(t+12<148*48))|(t>=148*48)
        t,y,b=t[keep],y[keep],b[keep]
        assert np.all(t[t>=132*48]-7*48-7>=5967)
    _,_,x,mask,paths=bank(w.filled,t,day,scales)
    blocks={'old':(t>=split[1]*day)&(t+12<job[2][2]*day)}
    if values is not None:
        blocks.update(april=(t>=4800)&(t+12<120*48),late=t>=148*48)
        assert all(int(k.sum())==948 for k in blocks.values())
    with np.load(OLD/'main'/(name+'.npz')) as old:
        np.testing.assert_array_equal(t[blocks['old']],old['t'])
        np.testing.assert_allclose(y[blocks['old']],old['y'])
        result=dict(scale=w.scale,mean=w.mean,peak=old['peak'],day=day)
        for tag,idx in blocks.items():
            result[tag+'_y']=y[idx]
            result[tag+'_t']=t[idx]
        for seed in SEEDS:
            state,_,_=train_one((xx,m),pp,target,scale,n,len(xx)-n,2,0.,seed,
                                CONFIG['epochs'],CONFIG['patience'])
            prob=probabilities(state,2,x,mask)
            a,_=combine(t,y,b,paths,prob,day)
            alt={k:predict(t,y,b,prob,paths,day/4,k) for k in ('no_level','no_change')}
            choice=min(alt,key=lambda k:abs(alt[k][:cut]-y[:cut]).mean())
            assert choice==str(old[f'select_name_{seed}'])
            result[f'choice_{seed}']=choice
            single=alt[choice]
            # Dispersion of the extra readout in V9 relative to the single strategy.
            extra=0 if choice=='no_level' else 1
            mu=read_refs(prob[...,None],paths)[extra]
            sd=np.sqrt((prob[:,extra,:,None]*(paths[:,extra]-mu[:,None])**2).sum(1))
            decay=.5**(4/day)
            e=matured(t,abs(y-b),decay)/np.maximum(matured(t,np.ones_like(y),decay),1e-12)
            trust=(e-sd)/(e+sd+1e-8)
            if values is not None:
                pool=pair(t,y,b,train_pool(data,seed,x,mask,paths),day)
            for tag,idx in blocks.items():
                preds=dict(v9=a[idx],select=single[idx],pooled=pool[idx] if values is not None else old[f'pooled_{seed}'])
                if tag=='old':
                    for model,v in preds.items():
                        np.testing.assert_allclose(v,old[f'{model}_{seed}'],rtol=1e-6,atol=1e-8)
                for model,v in dict(**preds,trust=trust[idx],err=e[idx]).items():
                    assert np.isfinite(v).all()
                    result[f'{tag}_{model}_{seed}']=v
    tmp=destination.with_suffix('.tmp.npz')
    np.savez(tmp,**result)
    tmp.replace(destination)
    return name


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    (OUT/'cache').mkdir(exist_ok=True,parents=True)
    with np.load(FILE) as z:
        d=dict(zip(z['series'].tolist(),z['values']))
    tasks=list(jobs('all'))+list(cohort())
    assert len(tasks)==315 and {j[0].name for j in tasks if j[3]==48}==set(d)
    with ProcessPoolExecutor(args.workers) as pool:
        for i,name in enumerate(pool.map(run,[(j,d.get(j[0].name)) for j in tasks]),1):
            print(i,name,flush=True)
