"""Condition V5 simplex weights on the quality of the retrieved continuations."""
import numpy as np
from scipy.optimize import minimize
from models.calibration import matured
from models.transfer import weights
from models.consistency import read_refs

# Feature ablations share the same six-hour on-line correction.
FEATURES = {'bias': (0,), 'distance': (0,1), 'spread': (0,2), 'feedback': (0,3),
            'current': (0,1,2), 'full': (0,1,2,3)}


def evidence(t, actual, base, p, paths, x, day):
    """Outputs predictions, online simplex priors and two sets of bounded covariates."""
    decay = .5**(4/day)
    f, a = read_refs(p,paths)
    u, v = weights(t,actual,base,f,a,decay)
    prior = np.stack((np.maximum(0.,1-u-v),u,v),axis=-1)
    experts = np.stack((base,f,a),axis=-1)
    counts = matured(t,np.ones_like(actual),decay)
    def recent(err):
        return matured(t,err,decay)/np.maximum(counts,1e-12)
    local_error = recent(np.abs(actual-base))
    signals = []
    for k,ref in enumerate((f,a)):
        # log1p(distance/training median) encoded by the V5 candidate builder.
        dist = (p[:,k]*x[:,:,k,None]).sum(1)
        distance = 2*np.exp(-dist)-1
        sd = np.sqrt((p[:,k]*(paths[:,k]-ref[:,None])**2).sum(1))
        err = recent(np.abs(actual-ref))
        relative = (local_error-err)/(local_error+err+1e-8)
        consistency = (local_error-sd)/(local_error+sd+1e-8)
        consistency = np.where(counts>0,consistency,0.)
        signals.append(np.stack((np.ones_like(sd),distance,consistency,relative),axis=-1))
    return experts, prior, np.stack(signals,axis=2)


def adjust(prior, logits):
    """Exponentially tilt the two history weights. Keep zero-mass sources inactive."""
    w = prior.copy()
    w[...,1:] *= np.exp(np.clip(logits,-30.,30.))
    return w/w.sum(-1,keepdims=True)


def calibrate(experts, prior, features, target):
    """One shared tiny log-linear gate. Fit only on fully matured calibration rows."""
    if not len(target) or len(target)!=len(experts):
        raise ValueError('Missing calibration labels')
    scale=max(1e-7,np.mean(np.abs((experts*prior).sum(-1)-target)))
    def cost(theta):
        w=adjust(prior,features@theta)
        yhat=(experts*w).sum(-1)
        r=(yhat-target)/scale
        # Smooth MAE at 5% of calibration MAE. Shrink to the identity adjustment.
        loss=np.hypot(r,.05)
        sensitivity=w[...,1:]*(experts[...,1:]-yhat[...,None])
        grad=np.einsum('th,thk,thkj->j',r/loss,sensitivity,features)/(r.size*scale)
        return loss.mean()+.005*(theta@theta),grad+.01*theta
    n=features.shape[-1]
    res=minimize(cost,np.zeros(n),jac=True,method='L-BFGS-B',bounds=[(-3.,3.)]*n)
    if not res.success or not np.isfinite(res.x).all():
        raise RuntimeError(res.message)
    return res.x


def evaluate(t, actual, base, p, paths, x, day, cut):
    """Evaluate on [cut, end), with a full horizon purge before the cut."""
    if not 0<cut<len(t):
        raise ValueError('No held-out period')
    train=t+actual.shape[1]<t[cut]
    experts,prior,signals=evidence(t,actual,base,p,paths,x,day)
    predictions={'original': (experts[cut:]*prior[cut:]).sum(-1)}
    coeff={}
    def apply(name,logits):
        w=adjust(prior[cut:],logits)
        predictions[name]=(experts[cut:]*w).sum(-1)
    apply('fixed',signals[cut:,:,:,2])
    for name,cols in FEATURES.items():
        subset=signals[...,list(cols)]
        theta=calibrate(experts[train],prior[train],subset[train],actual[train])
        coeff[name]=dict(zip(cols,theta))
        apply(name,subset[cut:]@theta)
    return predictions,coeff
