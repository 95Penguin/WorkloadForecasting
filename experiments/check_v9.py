"""Paired tests of the fixed reliability adjustment. Original warm and cold replays."""
from experiments.horizon_v8 import (CONFIG,load_job,probs,np,pd,torch,jobs,
                                    ProcessPoolExecutor,argparse)
from experiments.reliability_v9 import OUT
from models.reliability_v9 import evidence,adjust
from models.calibration import matured
from models.consistency import combine
from models.ranked_retrieval import Ranker


def controls(t,y,b,p,paths,x,valid,day):
    experts,prior,signals=evidence(t,y,b,p,paths,x,day)
    decay=.5**(4/day)
    count=matured(t,np.ones_like(y),decay)
    def avg(values):
        return matured(t,values,decay)/np.maximum(count,1e-12)
    err=avg(abs(y-b))
    def tilt(local,sd):
        return np.where(count>0,(local-sd)/(local+sd+1e-8),0.)
    def apply(z):
        return (experts*adjust(prior,z)).sum(-1)
    yield 'original',(experts*prior).sum(-1)
    yield 'fixed',apply(signals[...,2])
    yield 'constant',apply(-.5)
    yield 'constant_up',apply(.5)
    equal=valid/valid.sum(1,keepdims=True)
    results=[]
    lag=np.searchsorted(t,t-day)
    available=(t[lag]==t-day)
    for k in (0,1):
        ref=experts[...,k+1]
        sd=np.sqrt((p[:,k]*(paths[:,k]-ref[:,None])**2).sum(1))
        center=np.einsum('nd,ndh->nh',equal,paths[:,k])
        uniform=np.sqrt((equal[...,None]*(paths[:,k]-center[:,None])**2).sum(1))
        mean_sd=avg(sd)
        prev=np.where(available[:,None],sd[lag],mean_sd)
        results.append(dict(local_only=tilt(err,mean_sd),spread_only=tilt(mean_sd,sd),
                            uniform=tilt(err,uniform),yesterday=tilt(err,prev)))
    for name in results[0]:
        yield name,apply(np.stack([r[name] for r in results],-1))


def run(job):
    torch.set_num_threads(1)
    s,i,_,day=job
    w,b,x,valid,paths,cp,cut,t,y=load_job(job,True)
    rows=[]
    for seed in CONFIG['seeds']:
        p,_=probs('dual',cp['models'][f'dual_{seed}'][0],x,valid)
        single=Ranker(1)
        single.load_state_dict(cp['models'][f'single_{seed}'][0])
        with torch.no_grad():
            one=single(torch.tensor(x,dtype=torch.float32),torch.tensor(valid)).exp().numpy()
        for protocol,start in [('warm',0),('cold',cut)]:
            inputs=[z[start:] for z in (t,y,b,p,paths,x,valid)]
            outputs=dict(controls(*inputs,day))
            for variant,ranking in [('dual',p),('single',one),('swap',p[:,::-1])]:
                result,_=combine(t[start:],y[start:],b[start:],paths[start:],ranking[start:],day)
                if variant=='dual':
                    np.testing.assert_allclose(result,outputs['fixed'],atol=1e-8)
                else:
                    outputs[variant]=result
            for name,pred in outputs.items():
                diff=pred[cut-start:]-y[cut:]
                mae=abs(diff)
                assert np.isfinite(diff).all()
                rows.append(dict(dataset=s.dataset,series=s.name,fold=i,seed=seed,protocol=protocol,
                         model=name,windows=len(diff),z_mae=mae.mean(),z_rmse=np.sqrt((diff**2).mean()),
                         mae=w.scale*mae.mean(),rmse=w.scale*np.sqrt((diff**2).mean()),
                         wape=100*w.scale*mae.sum()/max(1e-9,np.abs(y[cut:]*w.scale+w.mean).sum()),
                         near=mae[:,:4].mean(),middle=mae[:,4:8].mean(),far=mae[:,8:].mean()))
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        runs=pd.DataFrame([r for group in pool.map(run,jobs('all')) for r in group])
    runs.to_csv(OUT/'control_runs.csv',index=False)
