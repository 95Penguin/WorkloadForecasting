"""Check a single-origin CPU implementation against the full vectorised replay."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from dataclasses import replace
from adaptive import design, discounted, learned_prior, align, fixed_prior
from fallback_v2 import route, outer_weights
from datasets import DAY, HORIZON as H, mqps, humas, micross
from evaluate_v2 import OUT, write
from forecast import make_windows, LONG, ANCHOR
from matching import SCALES


def prepare(w):
    state = {}
    p,risk,periodic,_,_ = design(w,DAY,state)
    x = w.filled
    discrepancy = np.abs(x[DAY:]-x[:-DAY])
    total = np.r_[0.,np.cumsum(discrepancy)]
    end = w.origins[w.train]-DAY+1
    state['season'] = np.sort((total[end]-total[end-DAY])/DAY)
    recent = w.history[w.train,-LONG:][:,::-1]
    prefixes = w.history[w.train][:, -1-np.arange(LONG)[None,:]-np.arange(1,4)[:,None]*DAY]
    centered = recent-recent[:,:3].mean(1,keepdims=True)
    distances = np.abs(prefixes-w.levels[w.train,:,None]-centered[:,None,:])
    state['scales'] = [max(np.median(distances[:,:,:s].mean(2)),1e-6) for s in SCALES]
    n = w.validation.sum()
    local, hist = p['local'], p['shift']
    state['strength'] = np.maximum(.5*np.mean((hist[:n]-local[:n])**2,0),1e-10)
    state['shift'] = np.stack(state['shift'])
    state['local'] = np.stack(state['local'])
    moments = discounted(w, DAY, local,hist,.5)[2]
    learned_prior(local,hist,risk['shift'],periodic,moments,w.target[w.validation],state)
    state['context'] = np.stack(state['context'])
    held = w.validation|w.test
    t = w.origins[held]
    first = w.validation & (w.origins<t[n//2])
    early = replace(w,validation=first,test=(w.validation&~first)|w.test)
    cut = first.sum()
    series = [w.paths[held,0],w.paths[held].mean(1),
              w.recent[held,:3].mean(1)[:,None]+(w.paths[held]-w.levels[held,:,None]).mean(1),
              p['context'], hist]
    paths,stats,priors,strengths = [],[],[],[]
    for arm in series:
        prior = fixed_prior(w,local,arm)
        pred,_,buf = discounted(w,DAY,local,arm,prior)
        val = discounted(early,DAY,local,arm,fixed_prior(early,local,arm))[0][:n-cut]
        paths.append(np.concatenate((val,pred)))
        priors.append(prior[0])
        strengths.append(np.maximum(.5*np.mean((arm[:n]-local[:n])**2,0),1e-10))
        stats.append(buf[n:])
    experts = np.stack(paths,2)
    out = route(t[cut:],x,experts,n-cut,DAY)[0]
    loss = route(t[cut:],x,experts,n-cut,DAY,return_loss=True)
    state['priors'],state['strengths'] = np.stack(priors),np.stack(strengths)
    return state, moments[n:], np.stack(stats,1), loss, out


def infer(x, moments, state, online=None):
    """x ends at the current origin. moments are the already matured online state."""
    now = x[-LONG:][::-1]
    days = x[-1-np.arange(LONG)[None,:]-np.arange(1,4)[:,None]*DAY]
    paths = x[np.arange(H)[None,:]-np.arange(1,4)[:,None]*DAY]
    levels = days[:,:ANCHOR].mean(1)
    change = paths-levels[:,None]
    local = state['local']@np.r_[1.,now]
    context = np.concatenate(([1.],now,days.ravel(),levels,paths.ravel()))
    distance = np.abs(days-levels[:,None]-(now-now[:ANCHOR].mean()))
    features = []
    for k,bw in zip(SCALES,state['scales']):
        d = distance[:,:k].mean(1)/bw
        weight = np.exp(d.min()-d)
        features.append((3*weight/weight.sum()-1)*change.T)
    arr = SimpleNamespace(origins=np.array([len(x)-1]), history=x[None,:],
                          levels=levels[None,:], paths=paths[None,:,:], filled=x)
    parts,_ = align(arr,DAY,6,bandwidths=state['bandwidths'])
    inputs = np.column_stack((np.broadcast_to(context,(H,len(context))),*features,
                              *(m[0][0] for m in parts)))
    hist = (inputs*state['shift']).sum(1)
    if online is not None:
        stats, loss = online
        raw = np.stack((paths[0], paths.mean(0),now[:3].mean()+change.mean(0),
                        state['context']@context,hist))
        strength = state['strengths']
        gates = np.clip((stats[:,:,0]+strength*state['priors'])/(stats[:,:,1]+strength),0.,1.)
        return np.sum(outer_weights(loss[None])[0]*(local+gates*(raw-local)).T,1)
    mismatch = np.mean([m[1] for m in parts])
    spread = np.mean([m[2][0] for m in parts],0)
    loc = np.searchsorted(state['mismatch'],mismatch)
    rank = np.array([np.searchsorted(col,s) for col,s in zip(state['spread'].T,spread)])
    risk = (loc+rank)*.5/len(state['mismatch'])
    discrepancy = np.abs(x[-DAY:]-x[-2*DAY:-DAY]).mean()
    periodic = np.searchsorted(state['season'],discrepancy)/len(state['season'])
    a,b,bias,amp = state['gate']
    lerr,herr = moments[:,2],moments[:,3]
    v = np.column_stack((risk-.5, np.full(H,periodic-.5),(lerr-herr)/(lerr+herr+1e-6),
                         np.tanh(np.abs(hist-local)/amp),np.linspace(-1,1,H), np.ones(H)))
    prior = 1/(1+np.exp(-(np.tanh(v@a)@b+bias)))
    strength = state['strength']
    g = np.clip((moments[:,0]+strength*prior)/(moments[:,1]+strength),0.,1.)
    return local+g*(hist-local)


def main():
    rows = []
    for s in (next(mqps()),next(humas()),next(micross())):
        w = make_windows(s.values,s.splits[0])
        state, moments, stats, losses, fallback = prepare(w)
        with np.load(OUT/'classical'/f'{s.dataset}_{s.name}_1.npz') as f:
            expected = f['shift_full']
        test = w.origins[w.test]
        elapsed = []
        latency = []
        for i in np.linspace(0,len(test)-1,105,dtype=int):
            x = w.filled[:test[i]+1]
            start = perf_counter()
            actual = infer(x,moments[i],state)
            elapsed.append((perf_counter()-start)*1000)
            np.testing.assert_allclose(actual,expected[i],atol=1e-7,rtol=1e-6)
            start = perf_counter()
            actual = infer(x,moments[i],state,(stats[i],losses[i]))
            latency.append((perf_counter()-start)*1000)
            np.testing.assert_allclose(actual,fallback[i],atol=1e-7,rtol=1e-6)
        weights = state['local'].size+state['shift'].size
        a,b,_,_ = state['gate']
        rows.append(dict(dataset=s.dataset,series=s.name,fold=1,
                         linear_and_gate_params=weights+a.size+b.size+1,
                         median_ms=np.median(elapsed[5:]),p95_ms=np.percentile(elapsed[5:],95),
                         fallback_params=weights+state['context'].size+state['priors'].size,
                         fallback_median_ms=np.median(latency[5:]),
                         fallback_p95_ms=np.percentile(latency[5:],95)))
    write('latency',rows)
    print(rows)


if __name__=='__main__':
    main()
