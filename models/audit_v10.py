"""Controlled variants for evaluating the frozen V9 pipeline."""
import numpy as np
from models.calibration import matured
from models.consistency import read_refs
from models.transfer import weights


def dates(t, day, train_end=None, horizon=12):
    """Same phase, with complete responses by the query or before train_end."""
    if day <= horizon:
        raise ValueError('A full continuation must be available')
    last=t-day
    if train_end is not None:
        last=last-day*np.maximum(0,(last+horizon-train_end)//day+1)
    return last[:,None]-day*np.arange(7)


def bank(filled,t,day,scale,train_end=None):
    end=dates(t,day,train_end)
    mask=end>=7
    if not mask.any(1).all():
        raise ValueError('Empty historical bank')
    q=filled[t[:,None]-np.arange(8)][:,None]
    hist=filled[np.maximum(0,end[...,None]-np.arange(8))]
    future=filled[np.maximum(0,end[...,None]+np.arange(1,13))]
    gap=hist[...,:3].mean(2)-q[...,:3].mean(2)
    d=hist-q
    features=np.stack([abs(d).mean(2),abs(d-gap[...,None]).mean(2),abs(gap),
                       abs(d[...,0]-d[...,-1]),abs(np.diff(d,axis=2)).mean(2)],-1)
    features=np.log1p(features/scale)
    features[~mask]=0.
    paths=np.stack([future,future-gap[...,None]],axis=1)*mask[:,None,:,None]
    return q,hist,features,mask,paths


def dtw(q,hist):
    """Unconstrained DTW, absolute point costs, fixed eight-point prefixes."""
    row=[np.zeros(hist.shape[:2])]+[np.inf]*hist.shape[-1]
    for i in range(q.shape[-1]):
        cur=[np.inf]
        for j in range(hist.shape[-1]):
            best=np.minimum(np.minimum(row[j],row[j+1]),cur[j])
            cur.append(best+abs(q[...,i]-hist[...,j]))
        row=cur
    return row[-1]


def distances(q,hist):
    diff=hist-q
    l2=np.sqrt((diff**2).mean(-1))
    aligned=diff-diff[...,:3].mean(-1,keepdims=True)
    shape=np.sqrt((aligned**2).mean(-1))
    a,b=q-q.mean(-1,keepdims=True),hist-hist.mean(-1,keepdims=True)
    denom=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    corr=np.divide((a*b).sum(-1),denom,out=np.zeros_like(l2),where=denom>1e-12)
    return dict(euclidean=l2,dtw=dtw(q,hist),pearson=1-np.clip(corr,-1,1),
                centered=shape,split_l2=np.stack([l2,shape],1))


def mass(distance,mask,rule):
    """Equal among k nearest (including ties) or continuous soft neighbors."""
    if distance.ndim==2:
        distance=np.repeat(distance[:,None],2,axis=1)
    valid=mask[:,None]
    d=np.where(valid,distance,np.inf)
    if rule.startswith('k'):
        k=int(rule[1:])
        cutoff=np.sort(d,axis=-1)[...,k-1:k]
        z=(valid & (d<=cutoff)).astype(float)
    else:
        # Temperature relative to typical distance in this query only.
        temp=float(rule)*np.maximum(np.where(valid,distance,0.).sum(-1,keepdims=True)/
                                     valid.sum(-1,keepdims=True),1e-8)
        z=np.exp(-(d-d.min(-1,keepdims=True))/temp)
    return z/z.sum(-1,keepdims=True)


def feedback(t,y,b,p,paths,day,cut,freeze=False,mad=False):
    """Freeze all label-dependent states at the first test query if requested."""
    refs=read_refs(p[...,None],paths).transpose(1,0,2)
    diff=paths-refs[:,:,None,:]
    if mad:
        spread=(p[...,None]*abs(diff)).sum(2)
    else:
        spread=np.sqrt((p[...,None]*diff**2).sum(2))
    decay=.5**(4/day)
    count=matured(t,np.ones_like(y),decay)
    err=matured(t,abs(y-b),decay)/np.maximum(count,1e-12)
    u,v=weights(t,y,b,refs[:,0],refs[:,1],decay)
    if freeze:
        if not 0<cut<len(t) or t[cut-1]+y.shape[1]>=t[cut]:
            raise ValueError('Calibration data must mature before testing')
        for z in (count,err,u,v):
            z[cut:]=z[cut]
    tilt=(err[:,None]-spread)/(err[:,None]+spread+1e-8)
    tilt=np.where(count[:,None]>0,tilt,0.)
    prior=np.stack([np.maximum(0.,1-u-v),u,v],1)
    prior[:,1:]*=np.exp(tilt)
    prior/=prior.sum(1,keepdims=True)
    pred=b+prior[:,1]*(refs[:,0]-b)+prior[:,2]*(refs[:,1]-b)
    return pred,refs,spread


def strata(p,spread,cut):
    """Compute fixed split thresholds on calibration rows, separately per lead."""
    neff=(p.sum(-1)**2)/(p**2).sum(-1)
    nmid=np.median(neff[:cut])
    low,high=np.quantile(spread[:cut],[.25,.75],axis=0)
    s=spread[cut:]
    n=neff[cut:,None]
    groups={'all':np.ones_like(s,dtype=bool)}
    for side,sel in [('low',(s<=low)&(low<high)),('high',(s>=high)&(low<high))]:
        groups[side]=sel
        groups[side+'_concentrated']=sel&(n<=nmid)
        groups[side+'_diffuse']=sel&(n>nmid)
    return groups,n,nmid
