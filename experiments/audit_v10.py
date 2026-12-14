"""Paired candidate selection, memory freshness and evidence diagnostics."""
from experiments.horizon_v8 import (load_job, CONFIG, ROOT, jobs, ProcessPoolExecutor,
                                    np, pd, torch, Ranker, argparse)
from models.audit_v10 import bank, distances, mass, feedback, strata
from models.consistency import combine
from models.transfer import weights
from utils.metrics import evaluate

OUT=ROOT/'results/v10'
RULES=('k1','k3','k5','0.1','0.5','1.0')


def choose(q,hist,valid,paths,b,t,y,day):
    """No test inputs or targets allowed in model selection."""
    options={'equal':{'k7':mass(np.zeros_like(valid,float),valid,'k7')}}
    for name,d in distances(q,hist).items():
        options[name]={r:mass(d,valid,r) for r in RULES}
    selection={}
    trials=[]
    for name,rules in options.items():
        losses={}
        for rule,p in rules.items():
            pred=combine(t,y,b,paths,p,day)[0]
            losses[rule]=abs(y-pred).mean()
        best=min(losses,key=losses.get)
        selection[name]=(best,losses[best])
        for rule,z in losses.items():
            trials.append(dict(model=name,rule=rule,val=z,selected=rule==best))
    return selection,trials


def run(job):
    torch.set_num_threads(1)
    s,i,split,day=job
    info=dict(dataset=s.dataset,series=s.name,fold=i)
    w,b,x,valid,paths,cp,cut,t,y=load_job(job,True)
    score=evaluate(w,s,split,day)
    assert t[cut-1]+12<t[cut] and t[cut]>=split[1]*day
    q,hist,xx,vv,pp=bank(w.filled,t,day,cp['scales'])
    np.testing.assert_array_equal(vv,valid)
    np.testing.assert_allclose(xx,x,atol=1e-10)
    np.testing.assert_allclose(pp,paths,atol=1e-10)
    _,_,xf,vf,pf=bank(w.filled,t,day,cp['scales'],split[0]*day)
    choices,trials=choose(q[:cut],hist[:cut],valid[:cut],paths[:cut],b[:cut],
                         t[:cut],y[:cut],day)
    winner=min(choices,key=lambda m:choices[m][1])
    rows,diagnostics=[],[]
    def record(name,pred,seed,protocol='warm'):
        for r in score(pred):
            if r['group'] in ('all','future_peak','stable','volatile','high_shift'):
                rows.append(dict(**info,model=name,protocol=protocol,seed=seed,**r))

    def both(name,p,seed):
        for protocol,start in [('warm',0),('cold',cut)]:
            pred=combine(t[start:],y[start:],b[start:],paths[start:],p[start:],day)[0]
            record(name,pred[cut-start:],seed,protocol)
            if protocol=='warm':
                warm=pred
        return warm

    all_dist=distances(q,hist)
    all_dist['equal']=np.zeros_like(valid,float)
    for name,d in all_dist.items():
        p=mass(d,valid,choices[name][0])
        both(name,p,0)
        if name==winner:
            both('val_choice',p,0)

    for seed in CONFIG['seeds']:
        def neural(mode,features,ok):
            net=Ranker(1 if mode=='single' else 2)
            net.load_state_dict(cp['models'][f'{mode}_{seed}'][0])
            with torch.no_grad():
                return net(torch.tensor(features,dtype=torch.float32),torch.tensor(ok)).exp().numpy()
        both('single',neural('single',x,valid),seed)
        p=neural('dual',x,valid)
        v9=both('v9',p,seed)
        pred,refs,spread=feedback(t,y,b,p,paths,day,cut)
        np.testing.assert_allclose(pred,v9,atol=1e-8)
        record('mad',feedback(t,y,b,p,paths,day,cut,mad=True)[0][cut:],seed)
        record('fixed_feedback',feedback(t,y,b,p,paths,day,cut,freeze=True)[0][cut:],seed)
        # Equalize the available number of same-phase candidates for short series.
        assert (vf<=valid).all()
        matched=neural('dual',x,vf)
        record('rolling_matched',combine(t,y,b,paths,matched,day)[0][cut:],seed)
        frozen=neural('dual',xf,vf)
        for mode,freeze in [('fixed_bank',False),('fixed_both',True)]:
            result=feedback(t,y,b,frozen,pf,day,cut,freeze=freeze)[0]
            record(mode,result[cut:],seed)

        f,a=refs[:,0],refs[:,1]
        u,v=weights(t,y,b,f,a,.5**(4/day))
        v5=b+u*(f-b)+v*(a-b)
        record('v5',v5[cut:],seed)
        truth=y[cut:]
        local=abs(b[cut:]-truth)
        for k,branch in enumerate(('level','change')):
            groups,n,nmid=strata(p[:,k],spread[:,k],cut)
            # Absolute concentration strata supplement validation-relative groups.
            groups['low_neff_le_1_5']=groups['low']&(n<=1.5)
            groups['low_neff_gt_1_5']=groups['low']&(n>1.5)
            err=abs(refs[cut:,k]-truth)
            for key,sel in groups.items():
                row=dict(**info,seed=seed,branch=branch,stratum=key,points=sel.sum(),
                         total=sel.size,threshold=nmid,windows=sel.any(1).sum())
                if sel.any():
                    row.update(neff=np.broadcast_to(n,sel.shape)[sel].mean(),
                        share_below_1_5=np.broadcast_to(n<=1.5,sel.shape)[sel].mean(),
                        lose=(err[sel]>local[sel]).mean(),branch_mae=err[sel].mean(),
                        local_mae=local[sel].mean(),v5=abs(v5[cut:]-truth)[sel].mean(),
                        v9=abs(v9[cut:]-truth)[sel].mean())
                diagnostics.append(row)
    for row in trials:
        row.update(**info,n_train_bank=vf[cut:].sum(1).mean(),n_rolling=valid[cut:].sum(1).mean(),best_method=row['model']==winner and row['selected'])
    return rows,diagnostics,trials


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--scope',choices=['all','pilot'],default='all')
    args=parser.parse_args()
    out=OUT if args.scope=='all' else OUT/'pilot'
    out.mkdir(exist_ok=True,parents=True)
    tables=[[],[],[]]
    with ProcessPoolExecutor(args.workers) as pool:
        for j,result in enumerate(pool.map(run,jobs(args.scope)),1):
            for dest,rows in zip(tables,result):
                dest.extend(rows)
            print(j,result[0][0]['series'],flush=True)
    for name,rows in zip(('runs','diagnostics','trials'),tables):
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
