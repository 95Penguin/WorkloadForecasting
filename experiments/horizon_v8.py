"""Train on V5 splits. Freeze lead rankers before replaying existing test folds."""
from experiments.retrieval import (CONFIG, ROOT, VERSION, argparse, hashlib, np, pd, torch,
                                   jobs, ProcessPoolExecutor, historical, score)
from experiments.retrieval_controls import prepare
from models.consistency import read_refs
from models.horizon_v8 import fit, HorizonRanker
from models.ranked_retrieval import candidates, Ranker
from dataclasses import replace

OUT = ROOT/'results/v8'
MODES = ('blocks','smooth')
HASH = hashlib.sha256(VERSION.encode()+b''.join((ROOT/f).read_bytes() for f in
    ['models/horizon_v8.py','models/consistency.py','experiments/horizon_v8.py','experiments/retrieval_controls.py'])).hexdigest()


def load_job(job, test):
    s,i,split,day = job
    if not test:
        data=s.values.copy()
        data[split[1]*day:]=0.
        job=(replace(s,values=data),i,split,day)
    w,b,(x,valid,paths),cp,cut,keep=prepare(job)
    end=len(b) if test else cut
    t,y=w.origins[keep][:end],w.target[keep][:end]
    assert t[cut-1]+12 < split[1]*day
    return w,b[:end],x[:end],valid[:end],paths[:end],cp,cut if test else 0,t,y


def training(w,day):
    val=w.origins[w.validation]
    tune=w.validation & (w.origins+12<val[len(val)//2])
    use=w.train|tune
    x,valid,paths,_=candidates(w,day)
    errors=[]
    for mode in ['raw','shape']:
        refs=np.stack(historical(w,day,mode=mode),axis=1)
        errors.append(np.abs(refs[w.train]-w.target[w.train,None]).mean((0,2)))
    scale=np.maximum(np.mean(errors,0),1e-6)
    return (*(torch.as_tensor(a[use],dtype=torch.bool if a is valid else torch.float32)
              for a in (x,valid,paths,w.target)),torch.tensor(scale,dtype=torch.float32),int(w.train.sum()))


def probs(mode,state,x,valid):
    net=Ranker(2) if mode=='dual' else HorizonRanker(mode)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        p=net(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(valid))
        if mode=='dual':
            p=p.exp().unsqueeze(-1)
        p=p.repeat_interleave(12//p.shape[-1],dim=-1).numpy()
    np.testing.assert_allclose(p.sum(2),1.,atol=2e-6)
    assert not np.any(p*(~valid[:,None,:,None]))
    return p,sum(a.numel() for a in net.parameters())


def execute(task):
    job,test,resume=task
    torch.set_num_threads(1)
    s,i,split,day=job
    key=f'{s.dataset}_{s.name}_{i}'
    w,b,x,valid,paths,cp,cut,t,y=load_job(job,test)
    dest=OUT/('test' if test else 'validation')/(key+'.csv')
    file=OUT/'checkpoints'/(key+'.pt')
    version=HASH+cp['version']+str((split,day))
    saved=None
    if (resume or test) and file.exists():
        data=torch.load(file,map_location='cpu',weights_only=True)
        if data['version']==version:
            saved=data['models']
    if test and saved is None:
        raise ValueError('Missing frozen checkpoint '+key)
    if saved is None:
        train=training(w,day)
        saved={f'{m}_{seed}':fit(m,seed,*train,CONFIG) for m in MODES for seed in CONFIG['seeds']}
        tmp=file.with_suffix('.tmp')
        torch.save(dict(version=version,models=saved),tmp)
        tmp.replace(file)
    rows=[]
    for mode in ('dual',*MODES):
        for seed in CONFIG['seeds']:
            state,chosen,trace=(cp['models'] if mode=='dual' else saved)[f'{mode}_{seed}']
            p,params=probs(mode,state,x,valid)
            refs=read_refs(p,paths)
            winners=p[cut:].argmax(2)
            meta=dict(dataset=s.dataset,series=s.name,fold=i,model=mode,seed=seed,
                      params=params,epochs=len(trace),best_epoch=chosen,
                      switch=(winners[:,:,0]!=winners[:,:,-1]).mean())
            rows.append(score(w,day,b,t,y,refs,paths,valid,None,cut,meta))
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)
    return key


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--scope',default='all',choices=['pilot','core','all'])
    args=parser.parse_args()
    for folder in ('checkpoints','validation','test'):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for key in pool.map(execute,((j,args.test,args.resume) for j in jobs(args.scope))):
            print(key,flush=True)
