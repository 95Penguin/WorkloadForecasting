"""Validation-only oracle diagnostics. No oracle features enter training or inference."""
from experiments.retrieval_controls import prepare, Ranker, CONFIG, jobs, torch, np, pd
from utils.protocol import ROOT
from models.transfer import weights

OUT = ROOT/'results/v8'


def oracle(paths, mask, y):
    # An arbitrary argmin would overcount changes when multiple days tie.
    errors = np.abs(paths-y[:,None,:]).reshape(len(y),-1,3,4).mean(-1)
    errors = np.where(mask[...,None],errors,np.inf)
    best = errors.min(1)
    winners = np.isclose(errors,best[:,None],rtol=1e-9,atol=1e-12)
    shared = errors.mean(-1).min(1)
    return dict(switch=1-winners.all(-1).any(1).mean(),
                near_far=1-(winners[:,:,0]&winners[:,:,2]).any(1).mean(),
                oracle_shared=shared.mean(), oracle_split=best.mean())


def probe(job):
    s,i,split,day=job
    w,b,(x,mask,paths),cp,cut,keep=prepare(job)
    t,y=w.origins[keep][:cut],w.target[keep][:cut]
    assert t[-1]+12 < split[1]*day
    b,x,mask,paths=b[:cut],x[:cut],mask[:cut],paths[:cut]
    info=dict(dataset=s.dataset,series=s.name,fold=i,windows=cut)
    out=[dict(**info,branch=name,**oracle(paths[:,k],mask,y))
         for k,name in enumerate(['level','change'])]
    rows=[]
    for seed in CONFIG['seeds']:
        net=Ranker(2)
        net.load_state_dict(cp['models'][f'dual_{seed}'][0])
        with torch.no_grad():
            p=net(torch.tensor(x,dtype=torch.float32),torch.tensor(mask)).exp().numpy()
        f,g=np.einsum('ntd,ntdh->tnh',p,paths)
        u,v=weights(t,y,b,f,g,.5**(4/day))
        pred=b+u*(f-b)+v*(g-b)
        for k,(name,ref) in enumerate([('level',f),('change',g)]):
            var=(p[:,k,:,None]*(paths[:,k]-ref[:,None])**2).sum(1)
            err=np.abs(ref-y)
            # Stratify within each lead. Ties at quantiles may overlap for constant signals.
            low,high=np.quantile(var,[.25,.75],axis=0)
            valid=high>low
            lo=(var<=low)&valid
            hi=(var>=high)&valid
            row=dict(**info,seed=seed,branch=name,check=np.abs(pred-y).mean())
            for label,z in [('error',err),('excess',err-np.abs(b-y)),
                            ('loses',(err>np.abs(b-y)).astype(float))]:
                for key,sel in [('low',lo),('high',hi)]:
                    row[label+'_'+key]=z[sel].mean() if sel.any() else np.nan
            rows.append(row)
    return out,rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    a,r=[],[]
    for job in jobs('all'):
        aa,rr=probe(job)
        a.extend(aa)
        r.extend(rr)
    for name,data in [('oracle',a),('spread',r)]:
        frame=pd.DataFrame(data)
        if name=='spread':
            keys=['dataset','series','fold','seed']
            ref=pd.read_csv(OUT.parent/'v5/validation_runs.csv',low_memory=False).query("model=='dual'").copy()
            ref['seed']=ref.seed.astype(int)
            np.testing.assert_allclose(frame.query("branch=='level'").set_index(keys).sort_index().check,
                ref.set_index(keys).sort_index().z_mae,rtol=1e-6)
        frame.to_csv(OUT/(name+'.csv'),index=False)
        print(frame.groupby(['dataset','branch']).mean(numeric_only=True).round(5).to_string())
