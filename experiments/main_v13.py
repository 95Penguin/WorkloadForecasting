"""Frozen V9, predeclared alternatives, no tuning on evaluation results."""
from experiments.holdout_v13 import OUT,cohort,jobs,key
from experiments.study_v12 import training,probabilities,train_one,CONFIG
from experiments.audit_v10 import choose
from models.audit_v10 import distances,mass,bank
from models.ranked_retrieval import candidates,Ranker
from models.consistency import combine
from models.variants_v12 import predict
from models.predictor import forecast
from models.selection import combine as pair
from utils.windows import make_windows
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor
import sys
from time import perf_counter

def pooled(net,x,mask,paths):
    # Jointly rank the two readouts of all dates, 112 parameters total.
    logits=net.score(x).transpose(1,2).masked_fill(~mask[:,None],-torch.inf)
    p=logits.flatten(1).softmax(1)
    return (p[...,None]*paths.flatten(1,2)).sum(1)


def train_pool(data,seed,x,valid,paths):
    xx,m,pp,y,norm,n=data
    torch.manual_seed(seed)
    net=Ranker(2)
    opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed)
    best=float('inf')
    def loss(ix):
        return (pooled(net,xx[ix],m[ix],pp[ix])-y[ix]).abs().mean()/norm.mean()
    for epoch in range(32):
        for ix in torch.randperm(n,generator=gen).split(512):
            opt.zero_grad(set_to_none=True)
            loss(ix).backward()
            opt.step()
        with torch.no_grad():
            val=loss(slice(n,None)).item()
            if val<best:
                best,at=val,epoch
                state={k:v.clone() for k,v in net.state_dict().items()}
            elif epoch-at>=6:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        return pooled(net,torch.tensor(x,dtype=torch.float32),torch.tensor(valid),
                      torch.tensor(paths,dtype=torch.float32)).numpy()


def setup(job):
    s,i,split,day=job
    w=make_windows(s.values,split,day)
    val=w.origins[w.validation]
    mid=val[len(val)//2]
    tune=w.validation&(w.origins+12<mid)
    use=(w.validation|w.test)&(w.origins>=mid)
    t,y=w.origins[use],w.target[use]
    cut=len(val)-len(val)//2
    assert w.origins[tune].max()+12<t[0] and t[cut-1]+12<t[cut]
    b=forecast(w,tune,[w.history[:,-24:]])[0][len(val)//2:]
    return w,t,y,cut,b


def run(job):
    torch.set_num_threads(1)
    name=key(job)
    file=OUT/'main'/(name+'.npz')
    if file.exists():
        return name+' saved'
    start=perf_counter()
    s,i,split,day=job
    w,t,y,cut,b=setup(job)
    data=training(w,day)
    xx,m,pp,target,scale,n=data
    _,_,_,scales=candidates(w,day)
    q,hist,x,valid,paths=bank(w.filled,t,day,scales)
    results=dict(t=t[cut:],y=y[cut:],local=b[cut:],yesterday=paths[cut:,0,0],
                 scale=w.scale,mean=w.mean,peak=np.nanquantile(s.values[:split[0]*day],.9))
    choices,_=choose(q[:cut],hist[:cut],valid[:cut],paths[:cut],b[:cut],
                     t[:cut],y[:cut],day)
    method=min(choices,key=lambda k:choices[k][1])
    d=distances(q,hist)
    d['equal']=np.zeros_like(valid,float)
    p=mass(d[method],valid,choices[method][0])
    results['rule_name']=method
    results['rule']=combine(t,y,b,paths,p,day)[0][cut:]
    results['rule_cold']=combine(t[cut:],y[cut:],b[cut:],paths[cut:],p[cut:],day)[0]
    for seed in CONFIG['seeds']:
        preds={}
        for heads in [1,2]:
            state,_,_=train_one((xx,m),pp,target,scale,n,len(xx)-n,heads,0.,seed,
                                CONFIG['epochs'],CONFIG['patience'])
            prob=probabilities(state,heads,x,valid)
            tag='single' if heads==1 else 'v9'
            preds[tag],alpha=combine(t,y,b,paths,prob,day)
            results[f'{tag}_cold_{seed}']=combine(t[cut:],y[cut:],b[cut:],paths[cut:],prob[cut:],day)[0]
        for alt in ('no_level','no_change','no_tilt'):
            preds[alt]=predict(t,y,b,prob,paths,day/4,alt)
        for label,names in [('select',['no_level','no_change']),('select3',['v9','no_level','no_change'])]:
            best=min(names,key=lambda k:abs(preds[k][:cut]-y[:cut]).mean())
            results[f'{label}_name_{seed}']=best
            preds[label]=preds[best]
        flat=train_pool(data,seed,x,valid,paths)
        preds['pooled']=pair(t,y,b,flat,day)
        for model,pred in preds.items():
            results[f'{model}_{seed}']=pred[cut:]
        if seed==42:
            results['weights']=alpha[cut:]
    assert all(np.isfinite(a).all() for a in results.values() if not isinstance(a,str))
    tmp=file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**results)
    tmp.replace(file)
    return f'{name} {perf_counter()-start:.2f}s'


if __name__=='__main__':
    (OUT/'main').mkdir(parents=True,exist_ok=True)
    tasks=list(jobs('all'))+list(cohort())
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,name in enumerate(pool.map(run,tasks),1):
            print(i,name,flush=True)
