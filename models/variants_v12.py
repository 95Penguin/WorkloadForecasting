"""Controlled V9 variations. The released V9 implementation stays unchanged."""
import numpy as np
from models.calibration import matured, ratio
from models.consistency import read_refs
from models.transfer import weights


def candidate_grid(w,day,days=7,prefix=8):
    """Use the same origins, level anchors and fill rules for all prefix lengths."""
    h=w.target.shape[1]
    if not 3<=prefix<=24 or days<1 or day<=h:
        raise ValueError("Bad candidate window or lead")
    t=w.origins
    end=t[:,None]-day*np.arange(1,days+1)
    valid=end>=prefix-1
    if not valid.any(1).all():
        raise ValueError('Need one complete candidate')
    past=w.filled[np.maximum(end[...,None]-np.arange(prefix),0)]
    future=w.filled[np.maximum(end[...,None]+np.arange(1,h+1),0)]
    q=w.filled[t[:,None]-np.arange(prefix)][:,None]
    gap=past[...,:3].mean(2)-q[...,:3].mean(2)
    d=past-q
    f=np.stack([abs(d).mean(2),abs(d-gap[...,None]).mean(2),abs(gap),
                abs(d[...,0]-d[...,-1]),abs(np.diff(d,axis=2)).mean(2)],axis=-1)
    scale=np.maximum(np.median(f[w.train[:,None]&valid],axis=0),1e-6)
    x=np.log1p(f/scale)
    x[~valid]=0.
    paths=np.stack((future,future-gap[...,None]),axis=1)
    paths*=valid[:,None,:,None]
    return x,valid,paths,scale


def predict(t,y,b,p,paths,half_steps,variant='full',cut=None):
    """Replay one change at a time, with only matured labels for each lead."""
    if half_steps<=0:
        raise ValueError("Invalid half-life")
    f,a=read_refs(p[...,None],paths)
    if variant=='local':
        return b
    if variant=='equal':
        return (b+f+a)/3.
    decay=.5**(1/half_steps)
    def pair(first,second):
        d=second-first
        return ratio(matured(t,d*(y-first),decay),matured(t,d*d,decay))
    if variant=='history_only':
        # No local error reference remains, so no dispersion tilt.
        return f+pair(f,a)*(a-f)
    if variant=='no_level':
        u,v=np.zeros_like(b),pair(b,a)
    elif variant=='no_change':
        u,v=pair(b,f),np.zeros_like(b)
    elif variant in ('full','no_tilt','no_feedback','freeze_final','static_prior'):
        u,v=weights(t,y,b,f,a,decay)
    else:
        raise ValueError(variant)
    if variant=='no_tilt':
        return b+u*(f-b)+v*(a-b)
    refs=np.stack([f,a],axis=1)
    sd=np.sqrt((p[...,None]*(paths-refs[:,:,None])**2).sum(2)).transpose(0,2,1)
    count=matured(t,np.ones_like(y),decay)
    local=matured(t,abs(y-b),decay)/np.maximum(count,1e-12)
    if variant in ('no_feedback','freeze_final'):
        if cut is None or not 0<cut<len(t) or t[cut-1]+y.shape[1]>=t[cut]:
            raise ValueError("Need separated calibration")
        for z in (u,v,local,count):
            z[cut:]=z[cut]
    if variant=='static_prior':
        u=v=np.full_like(b,1/3)
    tilt=(local[...,None]-sd)/(local[...,None]+sd+1e-8)
    tilt[count==0]=0.
    alpha=np.stack((np.maximum(0.,1-u-v),u,v),axis=-1)
    alpha[...,1:]*=np.exp(tilt)
    alpha/=alpha.sum(-1,keepdims=True)
    if variant=='freeze_final':
        # Auxiliary diagnostic, not the frozen-feedback ablation.
        alpha[cut:]=alpha[cut]
    return b+alpha[...,1]*(f-b)+alpha[...,2]*(a-b)
