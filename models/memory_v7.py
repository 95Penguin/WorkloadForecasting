"""Compare feedback horizons without changing retrieval or local forecasts."""
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import minimize
from models.calibration import matured,ratio
from models.transfer import weights

HOURS=(.5,1,2,6,12,24)


def variable(t,y,b,f,a,day,rate):
    """Exponentially discounted normal equations with causal per-lead decay.
    A missing origin uses the previous available rate, never a later one.
    """
    step=t-t[0]
    h=np.arange(1,b.shape[1]+1)
    age=step[-1]+1
    x,z,r=f-b,a-b,y-b
    events=np.zeros((age+len(h),len(h),5))
    events[step[:,None]+h,h-1]=np.stack([x*x,x*z,z*z,x*r,z*r],axis=2)
    last=np.searchsorted(step,np.arange(age),side='right')-1
    decay=np.exp2(-24*rate[last]/day)
    for j in range(1,age):
        events[j]+=decay[j,:,None]*events[j-1]
    xx,xz,zz,xy,zy=events[step].transpose(2,0,1)
    # Same simplex optimum as V5. Solve the interior and all edges.
    det=xx*zz-xz*xz
    ok=det>1e-12*np.maximum(xx*zz,1e-30)
    u=np.divide(xy*zz-zy*xz,det,where=ok,out=np.zeros_like(det))
    v=np.divide(zy*xx-xy*xz,det,where=ok,out=np.zeros_like(det))
    inside=ok&(u>=0)&(v>=0)&(u+v<=1)
    edge=ratio(zy-xy+xx-xz,xx+zz-2*xz)
    zero=np.zeros_like(det)
    best=np.full_like(det,np.inf)
    pred=b.copy()
    for p,q in [(zero,ratio(zy,zz)),(ratio(xy,xx),zero),(1-edge,edge),
                (np.where(inside,u,0.),np.where(inside,v,0.))]:
        cost=p*p*xx+q*q*zz+2*p*q*xz-2*(p*xy+q*zy)
        pred=np.where(cost<best,b+p*x+q*z,pred)
        best=np.minimum(best,cost)
    return pred


def signals(t,y,fast,slow,day):
    """Use only already observed short/long forecast errors."""
    def ew(v,hours):
        decay=.5**(24/(day*hours))
        return matured(t,v,decay)/np.maximum(matured(t,np.ones_like(v),decay),1e-9)
    e=y-slow
    recent=ew(abs(e),2)
    bias=abs(ew(e,2))/(recent+1e-8)
    long=ew(abs(e),24)
    surge=(recent-long)/(recent+long+1e-8)
    other=ew(abs(y-fast),2)
    advantage=(recent-other)/(recent+other+1e-8)
    return np.stack([np.ones_like(e),bias,surge,advantage],axis=-1)


def fit_gate(x,y,fast,slow):
    """Four-parameter regularized logistic learner, validation only.
    Target: lower absolute error at one hour vs 24 hours. Ignore ties.
    """
    diff=np.abs(y-slow)-np.abs(y-fast)
    importance=np.abs(diff)
    importance/=max(importance.sum(),1e-8)
    def cost(c):
        z=x@c
        loss=(importance*(np.logaddexp(0,z)-z*(diff>0))).sum()
        grad=np.einsum('ij,ijk->k',importance*(expit(z)-(diff>0)),x)
        return loss+.005*(c@c),grad+.01*c
    res=minimize(cost,np.zeros(4),jac=True,method='L-BFGS-B')
    if not res.success:
        raise ValueError(res.message)
    return res.x


def compare(t,y,b,f,a,day,cut):
    if t[cut-1]+b.shape[1]>=t[cut]:
        raise ValueError('Calibration overlaps evaluation')
    preds={}
    for hours in HOURS:
        u,v=weights(t,y,b,f,a,.5**(24/(day*hours)))
        preds[f'h{hours}']=b+u*(f-b)+v*(a-b)
    def validation(p):
        return abs(p[:cut]-y[:cut]).mean()
    best=min(preds,key=lambda name:validation(preds[name]))
    preds['tuned']=preds[best]
    experts=np.stack([b,f,a],axis=2)
    loss=np.stack([matured(t,abs(y-p),1.) for p in (b,f,a)],axis=2)
    def hedge(eta):
        return (softmax(-eta*loss,axis=2)*experts).sum(2)
    eta=min((.01,.1,1.,10.,100.),key=lambda r:validation(hedge(r)))
    preds['hedge']=hedge(eta)
    preds['equal']=experts.mean(2)
    fast,slow=preds['h1'],preds['h24']
    x=signals(t,y,fast,slow,day)
    c=fit_gate(x[:cut],y[:cut],fast[:cut],slow[:cut])
    stat=np.clip(x[...,1]*np.maximum(x[...,2],0)*2,0,1)
    learned=expit(x@c)
    # Interpolate on the log half-life scale, from 24 h to 1 h.
    for key,g in [('drift',stat),('learned',learned)]:
        rate=np.power(24.,g-1.)
        preds[key]=variable(t,y,b,f,a,day,rate)
    preds['gate_mix']=learned*fast+(1-learned)*slow
    preds['equal_mix']=.5*(fast+slow)
    return {k:p[cut:] for k,p in preds.items()},best,eta,c
