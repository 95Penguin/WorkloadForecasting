"""Single-scale retrieval with one constrained online calibration.

B: local predictor. F: weighted historical continuations. A: F shifted to
the current level. Fit (1-u-v)*B + u*F + v*A on the probability simplex.
"""
import numpy as np
from .calibration import matured, ratio
from .historical_matching import retrieve
from .predictor import forecast


def weights(times, actual, base, absolute, aligned, decay):
    """Minimize discounted squared error per lead, using only matured labels.

    A convex quadratic on the triangle attains its minimum at the stationary
    point or on one of three edges. Degenerate cases only need the edges.
    """
    x, z, y = absolute-base, aligned-base, actual-base
    def acc(values):
        return matured(times, values, decay)
    xx, xz, zz = acc(x*x), acc(x*z), acc(z*z)
    xy, zy = acc(x*y), acc(z*y)
    det = xx*zz-xz*xz
    usable = det > 1e-12*np.maximum(xx*zz,1e-30)
    u = np.divide(xy*zz-zy*xz,det,out=np.zeros_like(det),where=usable)
    v = np.divide(zy*xx-xy*xz,det,out=np.zeros_like(det),where=usable)
    interior = usable & (u>=0) & (v>=0) & (u+v<=1)
    # First edge is the local-to-aligned blend, also used for cold starts.
    zero = np.zeros_like(x)
    boundary = ratio(zy-xy+xx-xz,xx+zz-2*xz)
    candidates = [(zero,ratio(zy,zz)),(ratio(xy,xx),zero),(1-boundary,boundary),
                  (np.where(interior,u,0.),np.where(interior,v,0.))]
    best = np.full_like(x,np.inf)
    a,b = zero,zero
    for u,v in candidates:
        cost = u*u*xx+v*v*zz+2*u*v*xz-2*(u*xy+v*zy)
        a,b = np.where(cost<best,u,a),np.where(cost<best,v,b)
        best = np.minimum(best,cost)
    return a,b


def historical(w, day, days=7, mode='shape'):
    delta,_,mass = retrieve(w,day,days,mode)
    anchors = w.origins[:,None]-np.arange(1,days+1)*day
    previous = w.filled[np.maximum(anchors[...,None]-np.arange(3),0)].mean(2)
    absolute = delta+(mass*previous).sum(1,keepdims=True)
    aligned = delta+w.recent[:,:3].mean(1,keepdims=True)
    return absolute,aligned


def predict(w,day,controls=False):
    """Output test forecasts. First half of validation tunes ridge, rest warms feedback."""
    held = w.validation | w.test
    times = w.origins[held]
    n = int(w.validation.sum())
    start = n//2
    cut = n-start
    tune = w.validation & (w.origins+w.target.shape[1]<times[start])
    if not tune.any() or times[n-1]+w.target.shape[1]>=times[n]:
        raise ValueError('Need separated tuning, calibration and test periods')
    local,_ = forecast(w,tune,[w.history[:,-24:]])
    base = local[start:]
    times, actual = times[start:],w.target[held][start:]
    decay = .5**(4/day)
    outputs = {}
    def pair(days=7,mode='shape'):
        return tuple(p[held][start:] for p in historical(w,day,days,mode))
    def mix(a,b,f,g):
        return (base+a*(f-base)+b*(g-base))[cut:]
    f,g = pair()
    u,v = weights(times,actual,base,f,g,decay)
    outputs['joint'] = mix(u,v,f,g)
    if controls:
        from .selection import combine
        outputs['absolute'] = combine(times,actual,base,f,day)[cut:]
        outputs['aligned'] = combine(times,actual,base,g,day)[cut:]
        outputs['no_local'] = combine(times,actual,f,g,day)[cut:]
        a,b = weights(times,actual,base,f,g,1.)
        outputs['frozen'] = mix(a[cut],b[cut],f,g)
        for name,days,mode in [('uniform7',7,'equal'),('raw7',7,'raw'),('shape3',3,'shape')]:
            s,t = pair(days,mode)
            a,b = weights(times,actual,base,s,t,decay)
            outputs[name] = mix(a,b,s,t)
    return outputs, np.stack((1-u-v,u,v),axis=-1)[cut:]
