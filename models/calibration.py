"""Estimate the usefulness of a proposed correction, independently per horizon."""
import numpy as np
from scipy.signal import lfilter


def matured(origins, evidence, decay):
    """Discount by elapsed clock ticks, including gaps. Forecast u,h is known at u+h."""
    times = origins-origins[0]
    if np.any(np.diff(times)<=0) or not 0 < decay <= 1:
        raise ValueError('Require increasing times and a valid decay')
    h = np.arange(1,evidence.shape[1]+1)
    events = np.zeros((times[-1]+1+len(h),len(h)))
    events[times[:,None]+h,h-1] = evidence
    return lfilter([1.], [1.,-decay], events, axis=0)[times]


def ratio(num, den, default=.5):
    out = np.broadcast_to(default, num.shape).astype(float, copy=True)
    return np.clip(np.divide(num,den,out=out,where=den>1e-12),0.,1.)


def calibrate(times, actual, b, m, high, cut, day):
    """Prefix [0,cut) is the calibration period. Return test weights only."""
    if not 0 < cut < len(times) or times[cut-1]+b.shape[1] >= times[cut]:
        raise ValueError('Calibration targets must mature before the test period')
    d = m-b
    # Minimize sum (y-b-g*d)^2. d*(y-b) measures alignment with base errors.
    num, den = d*(actual-b), d*d
    decay = .5**(4/day)  # six hours
    def fit(mask, factor):
        return ratio(matured(times,num*mask,factor),matured(times,den*mask,factor))
    static = fit(1,1)[cut]
    adaptive = fit(1,decay)[cut:]
    conditional, frozen = [], []
    for group in (~high, high):
        conditional.append(fit(group,decay)[cut:])
        frozen.append(fit(group,1)[cut])
    def hedge(rate):
        gains = np.abs(actual-b)-np.abs(actual-m)
        return 1/(1+np.exp(np.clip(-rate*matured(times,gains,1),-60,60)))
    def score(rate):
        return np.abs((actual-b-hedge(rate)*d)[:cut]).mean()
    eta = min((.01,.1,1.,10.,100.),key=score)
    return dict(equal_mix=np.full_like(adaptive,.5), fixed=np.broadcast_to(static,adaptive.shape),
                hedge_pair=hedge(eta)[cut:], feedback=adaptive,
                spread_only=np.where(high[cut:],frozen[1],frozen[0]),
                conditional=np.where(high[cut:],conditional[1],conditional[0])), eta
