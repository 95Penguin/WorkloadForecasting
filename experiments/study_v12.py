"""V9 sensitivity and component interventions on the 75 development splits."""
from experiments.horizon_v8 import (load_job,training,CONFIG,ROOT,torch,np,pd,
                                    jobs,ProcessPoolExecutor,argparse,Ranker)
from models.ranked_retrieval import train_one
from models.variants_v12 import candidate_grid,predict
from models.consistency import combine
from utils.metrics import evaluate
from time import perf_counter

OUT=ROOT/'results/v12'
GRID={'full':(7,8),'days3':(3,8),'days5':(5,8),'prefix4':(7,4),'prefix16':(7,16)}
REMOVE=['local','no_level','no_change','no_tilt','no_feedback','equal','history_only','static_prior']


def probabilities(state,heads,x,valid):
    net=Ranker(heads)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return net(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(valid)).exp().numpy()


def run(job):
    torch.set_num_threads(1)
    s,i,split,day=job
    w,b,x0,v0,p0,cp,cut,t,y=load_job(job,True)
    name=f'{s.dataset}_{s.name}_{i}'
    val=w.origins[w.validation]
    mid=val[len(val)//2]
    tune=w.validation&(w.origins+12<mid)
    fit=w.train|tune
    replay=(w.validation|w.test)&(w.origins>=mid)
    np.testing.assert_array_equal(t,w.origins[replay])
    assert w.origins[fit].max()+12<t[0] and t[cut-1]+12<t[cut]
    # Fix the training loss scales to those of V5 across all sensitivity variants.
    scale,n=training(w,day)[-2:]
    nv=int(tune.sum())
    label=torch.as_tensor(w.target[fit],dtype=torch.float32)
    score=evaluate(w,s,split,day)
    rows,training_rows=[],[]
    for tag,(days,length) in GRID.items():
        x,valid,paths,scales=candidate_grid(w,day,days,length)
        if tag=='full':
            for a,z in zip((x[replay],valid[replay],paths[replay],scales),(x0,v0,p0,cp['scales'])):
                np.testing.assert_array_equal(a,z)
        xx=torch.as_tensor(x[fit],dtype=torch.float32)
        ok=torch.as_tensor(valid[fit])
        bank=torch.as_tensor(paths[fit],dtype=torch.float32)
        x,valid,paths=x[replay],valid[replay],paths[replay]
        for seed in CONFIG['seeds']:
            info=dict(dataset=s.dataset,series=s.name,fold=i,seed=seed)
            start=perf_counter()
            state,epoch,curve=train_one((xx,ok),bank,label,scale,n,nv,2,0.,seed,
                                        CONFIG['epochs'],CONFIG['patience'])
            elapsed=perf_counter()-start
            if tag=='full':
                original=cp['models'][f'dual_{seed}']
                assert epoch==original[1]
                np.testing.assert_allclose(curve,original[2],rtol=1e-6)
                for k,v in state.items():
                    torch.testing.assert_close(v,original[0][k])
            training_rows.append(dict(**info,model=tag,seconds=elapsed,best_epoch=epoch,
                                      epochs=len(curve),val=min(curve),train_windows=n,tune_windows=nv))
            prob=probabilities(state,2,x,valid)
            def add(model,forecast):
                for r in score(forecast[cut:]):
                    if r['group'] in ('all','future_peak','stable','volatile','high_shift'):
                        rows.append(dict(**info,model=model,**r))
            full=combine(t,y,b,paths,prob,day)[0]
            add(tag,full)
            if tag=='full':
                np.testing.assert_allclose(predict(t,y,b,prob,paths,day/4),full,atol=1e-8)
                single=probabilities(cp['models'][f'single_{seed}'][0],1,x,valid)
                add('single',combine(t,y,b,paths,single,day)[0])
                for hours in (3,12):
                    add(f'hours{hours}',predict(t,y,b,prob,paths,hours*day/24))
                for variant in REMOVE:
                    add(variant,predict(t,y,b,prob,paths,day/4,variant,cut))
    for sub,data in [('runs',rows),('fits',training_rows)]:
        dest=OUT/sub/(name+'.csv')
        tmp=dest.with_suffix('.tmp')
        pd.DataFrame(data).to_csv(tmp,index=False)
        tmp.replace(dest)
    return name


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--scope',choices=['pilot','all'],default='all')
    args=parser.parse_args()
    for d in ['runs','fits']:
        (OUT/d).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for j,key in enumerate(pool.map(run,jobs(args.scope)),1):
            print(j,key,flush=True)
