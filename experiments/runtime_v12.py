"""One CPU thread. Five fresh processes. Batch throughput, not live latency."""
from experiments.horizon_v8 import (ROOT, CONFIG, training, jobs, np, pd, torch, Ranker)
from models.ranked_retrieval import train_one
from models.variants_v12 import predict
from models.consistency import combine
from models.audit_v10 import bank
from models.predictor import forecast
from utils.windows import make_windows, robust_ridge
from time import perf_counter
from multiprocessing import get_context
from pathlib import Path
import resource
import sys

OUT=ROOT/'results/v12'


def measure(job):
    s,i,split,day=job
    torch.set_num_threads(1)
    seed=42
    start=perf_counter()
    w=make_windows(s.values,split,day)
    vt=w.origins[w.validation]
    mid=vt[len(vt)//2]
    tune=w.validation&(w.origins+12<mid)
    use=(w.validation|w.test)&(w.origins>=mid)
    t,y=w.origins[use],w.target[use]
    cut=int(w.validation[use].sum())
    _,reg=forecast(w,tune,[w.history[:,-24:]])
    data=np.column_stack([np.ones(w.train.sum()),w.history[w.train,-24:]])
    beta=np.column_stack([robust_ridge(data,v,r) for v,r in zip(w.target[w.train].T,reg)])
    x,mask,paths,target,norm,n=training(w,day)
    state,epoch,curve=train_one((x,mask),paths,target,norm,n,int(tune.sum()),
                               2,0.,seed,CONFIG['epochs'],CONFIG['patience'])
    elapsed=perf_counter()-start
    key=f'{s.dataset}_{s.name}_{i}'
    cp=torch.load(ROOT/'results/v5/checkpoints'/f'{key}.pt',map_location='cpu',weights_only=True)
    for k,v in state.items():
        torch.testing.assert_close(v,cp['models']['dual_42'][0][k])
    dual=Ranker(2).eval()
    dual.load_state_dict(state)
    single=Ranker(1).eval()
    single.load_state_dict(cp['models']['single_42'][0])
    def replay(mode):
        recent=w.filled[t[:,None]+np.arange(-23,1)]
        b=np.column_stack([np.ones(len(t)),recent])@beta
        if mode=='local':
            return b
        _,_,features,valid,series=bank(w.filled,t,day,cp['scales'])
        net=single if mode=='single' else dual
        with torch.no_grad():
            p=net(torch.tensor(features,dtype=torch.float32),torch.tensor(valid)).exp().numpy()
        if mode=='no_tilt':
            return predict(t,y,b,p,series,day/4,'no_tilt')
        return combine(t,y,b,series,p,day)[0]

    rows=[]
    for mode in ['local','single','no_tilt','full']:
        pred=replay(mode)
        mae=abs(y[cut:]-pred[cut:]).mean()
        source=pd.read_csv(OUT/'runs'/(key+'.csv'))
        ref=source[(source.seed==seed)&(source.group=='all')&(source.model==mode)].z_mae.item()
        np.testing.assert_allclose(mae,ref,rtol=1e-6)
        times=[]
        for j in range(11):
            tick=perf_counter()
            replay(mode)
            times.append(1000*(perf_counter()-tick))
        rows.append(dict(dataset=s.dataset,series=s.name,fold=i,seed=seed,model=mode,
                         windows=len(t),z_mae=mae,median_batch_ms=np.median(times),
                         p90_batch_ms=np.quantile(times,.9),amortized_us=1000*np.median(times)/len(t),
                         ridge_coeffs=beta.size,ranking_params=0 if mode=='local' else
                         sum(p.numel() for p in dual.parameters())))
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    return rows,dict(dataset=s.dataset,series=s.name,fit_pipeline_seconds=elapsed,
                     process_peak_mib=peak,epochs=len(curve),best_epoch=epoch)


if __name__=='__main__':
    first={}
    for job in jobs('all'):
        first.setdefault(job[0].dataset,job)
    rows,stats=[],[]
    with get_context('spawn').Pool(1,maxtasksperchild=1) as pool:
        for measurements,meta in pool.imap(measure,first.values(),chunksize=1):
            rows.extend(measurements)
            stats.append(meta)
            print(meta,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'runtime.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/'resources.csv',index=False)
    print(pd.DataFrame(rows).pivot(index='model',columns='dataset',values='amortized_us').round(2))
