"""Assess the V9 adjustments separately on the original and lead-aware retrieval."""
from experiments.horizon_v8 import (CONFIG,ROOT,OUT as V8,load_job,probs,HASH,np,pd,
                                    torch,jobs,ProcessPoolExecutor,argparse)

OUT=ROOT/'results/v9'


def run(task):
    from models.reliability_v9 import evaluate
    job,test=task
    torch.set_num_threads(1)
    s,i,split,day=job
    key=f'{s.dataset}_{s.name}_{i}'
    w,b,x,valid,paths,cp,cut,t,y=load_job(job,test)
    saved=torch.load(V8/'checkpoints'/(key+'.pt'),weights_only=True,map_location='cpu')
    if saved['version']!=HASH+cp['version']+str((split,day)):
        raise ValueError('Stale checkpoint: '+key)
    if not test:
        cut=len(t)//2
    rows=[]
    for mode in ('dual','smooth'):
        for seed in CONFIG['seeds']:
            state=(cp if mode=='dual' else saved)['models'][f'{mode}_{seed}'][0]
            p,_=probs(mode,state,x,valid)
            preds,coeff=evaluate(t,y,b,p,paths,x,day,cut)
            for adj,pred in preds.items():
                err=pred-y[cut:]
                assert np.isfinite(err).all()
                mae=np.abs(err)
                row=dict(dataset=s.dataset,series=s.name,fold=i,model=mode+'_'+adj,seed=seed,
                         windows=len(pred),calibration=(t+12<t[cut]).sum(),
                         z_mae=mae.mean(),mae=w.scale*mae.mean(),
                         rmse=w.scale*np.sqrt((err**2).mean()),
                         wape=100*w.scale*mae.sum()/max(1e-9,np.abs(y[cut:]*w.scale+w.mean).sum()),
                         near=mae[:,:4].mean(),middle=mae[:,4:8].mean(),far=mae[:,8:].mean())
                for j,value in coeff.get(adj,{}).items():
                    row[f'coef{j}']=value
                rows.append(row)
    dest=OUT/('test' if test else 'validation')/(key+'.csv')
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)
    return key


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    (OUT/('test' if args.test else 'validation')).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for key in pool.map(run,((j,args.test) for j in jobs('all'))):
            print(key,flush=True)
