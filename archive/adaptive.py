"""Second-round candidates. All time indices use the native sample interval."""
import hashlib
from time import perf_counter

import numpy as np

from datasets import DATA, DAY, HORIZON as H, Series
from forecast import RECENT, LONG, ANCHOR, PENALTIES, predict_step
from matching import SCALES, match, percentile, uncertainty, fuse, feedback


def external(reserve=False):
    folder = DATA/'external'
    if reserve:
        folder = folder/'holdout'
    digest, filename = (folder/'SHA256SUMS').read_text().split()
    path = folder/filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Invalid ChronoGraph subset")
    table = np.genfromtxt(path, delimiter=",", names=True)
    np.testing.assert_array_equal(table['unix_time'], 1735689600+1800*np.arange(4800))
    for name in table.dtype.names[1:]:
        yield Series('ChronoGraph30' if reserve else 'ChronoGraph', name, np.datetime64('2025-01-01T00:00'),
                     table[name], ((60,80,100),))


def align(w, day, radius, *, bandwidths=None, fitted=None):
    """Select a prefix per day and scale. Following values never enter selection."""
    t = w.origins
    now = w.history[:, -LONG:][:, ::-1]
    base = now[:, :ANCHOR].mean(1)
    offsets = np.arange(-radius, radius+1)
    horizons = np.arange(1,H+1)
    if H+radius >= day:
        raise ValueError("Candidate reaches future")
    matches = []
    shifts = []
    for size in SCALES:
        ref = now[:, :size] - base[:, None]
        trend = ref[:, 0] - ref[:, -1]
        costs, changes = [], []
        for k in (1,2,3):
            centers = t[:, None] - k*day + offsets
            idx = centers[..., None] - np.arange(size)
            # Avoid a wrap around the beginning of the series.
            prefix = w.filled[np.maximum(idx, 0)]
            level = prefix[:, :, :ANCHOR].mean(2)
            dist = np.abs(prefix-level[...,None]-ref[:,None,:]).mean(2)
            diff = np.abs(prefix[:,:,0]-prefix[:,:,-1]-trend[:,None])
            cost = .75*dist + .25*diff
            cost[idx[:, :, -1] < 0] = np.inf
            costs.append(cost)
        bandwidth = (max(np.median(np.stack(costs, 1)[w.train, :, radius]), 1e-6)
                     if bandwidths is None else bandwidths[size])
        if fitted is not None:
            fitted[size] = bandwidth
        # Penalty expressed in units of the training median, per 30 min of displacement.
        weights, displacements = [], []
        for k, cost in enumerate(costs, 1):
            normalized = cost/bandwidth + .25*np.abs(offsets)*48/day
            best = normalized.argmin(1)
            weights.append(normalized[np.arange(len(t)), best])
            delta = offsets[best]
            displacements.append(delta)
            center = t-k*day+delta
            level = w.filled[center[:,None]-np.arange(ANCHOR)].mean(1)
            changes.append(w.filled[center[:,None]+horizons]-level[:,None])
        cost = np.stack(weights, 1)
        closest = cost.min(1)
        scores = np.exp(closest[:,None]-cost)
        scores /= scores.sum(1, keepdims=True)
        paths = np.stack(changes, 1)
        # Correction to the unshifted three-day mean. Preserve one channel per scale.
        signal = (paths*scores[...,None]).sum(1) - (w.paths-w.levels[...,None]).mean(1)
        matches.append((signal, closest, paths.std(1)))
        shifts.append(np.stack(displacements, 1))
    return matches, np.stack(shifts, 1)


def seasonal_risk(w, day):
    # Causal one-day lag discrepancy over the most recent day.
    a = w.filled
    diff = np.abs(a[day:]-a[:-day])
    total = np.r_[0., np.cumsum(diff)]
    end = w.origins-day+1
    return percentile((total[end]-total[end-day])/day, w.train)


def design(w, day, state=None):
    """Generate all out-of-training forecasts and reliability covariates."""
    held = w.validation | w.test
    t = w.origins
    now = w.history[:, -LONG:][:, ::-1]
    past = w.filled[t[:,None,None]-day*np.arange(1,4)[None,:,None]-np.arange(LONG)]
    matches = [match(w, now, past, s) for s in SCALES]
    context = (now[:, RECENT:], past.reshape(len(t), -1), w.levels, w.paths.reshape(len(t), -1))
    periodic = seasonal_risk(w, day)[held]
    start = perf_counter()
    scans = {}
    diagnostics = []
    for label, radius in [('zero',0), ('narrow',max(1,day//96)), ('shift',max(1,day//48))]:
        if day == 48 and label == 'narrow':
            radius = 2  # External sensitivity arm uses a wider +/- 60 min.
        bandwidths = {} if state is not None and label=='shift' else None
        scans[label], offsets = align(w, day, radius, fitted=bandwidths)
        if bandwidths is not None:
            state['bandwidths'] = bandwidths
            state['mismatch'] = np.sort(np.mean([m[1] for m in scans[label]],0)[w.train])
            state['spread'] = np.sort(np.mean([m[2] for m in scans[label]],0)[w.train],axis=0)
        for i, size in enumerate(SCALES):
            chosen = offsets[w.test, i]
            diagnostics.append(dict(arm=label, prefix_bins=size, radius_bins=radius,
                                    moved_fraction=np.mean(chosen!=0),
                                    mean_abs_minutes=np.abs(chosen).mean()*1440/day))
    prep = perf_counter()-start
    predictions, covariates, timings = {}, {}, {}
    changes = w.paths-w.levels[...,None]
    for h in range(H):
        daily = changes[:,:,h]
        extra = tuple((3*weight-1)*daily for weight, _ in matches)
        designs = {'local':(now[:, RECENT:],), 'context':context, 'single':(*context, extra[1]),
                   'multi':(*context, *extra)}
        for arm, data in scans.items():
            designs[arm] = (*designs['multi'], *(m[0][:,h] for m in data))
        for name, design_x in designs.items():
            clock = perf_counter()
            coefs = state.setdefault(name,[]) if state is not None else None
            p = predict_step(w, design_x, h, with_validation=True, coefficients=coefs)
            timings[name] = timings.get(name, 0.)+perf_counter()-clock
            predictions.setdefault(name, np.empty((held.sum(), H)))[:,h] = p
        for arm in ('context','single','multi',*scans):
            if arm in scans:
                mismatch = np.mean([m[1] for m in scans[arm]], axis=0)
                spread = np.mean([m[2][:,h] for m in scans[arm]], axis=0)
                risk = .5*(percentile(mismatch,w.train)+percentile(spread,w.train))
            else:
                risk = uncertainty(w, matches[1:2] if arm=='single' else matches, daily)
            covariates.setdefault(arm, np.empty((held.sum(),H)))[:,h] = risk[held]
    timings['three_scans'] = prep
    return predictions, covariates, periodic, diagnostics, timings


def dense_ridge(w):
    x = w.history[w.train]
    y = w.target[w.train]
    held = w.validation | w.test
    xm, ym = x.mean(0), y.mean(0)
    x = x-xm
    gram = x.T@x
    rhs = x.T@(y-ym)
    forecasts = np.stack([(w.history[held]-xm)@np.linalg.solve(
        gram+p*len(x)*np.eye(len(gram)),rhs)+ym for p in PENALTIES])
    errors = np.abs(forecasts[:, :w.validation.sum()] - w.target[w.validation]).mean(1)
    return np.column_stack([forecasts[i,:,h] for h,i in enumerate(errors.argmin(0))])


def rolling_stats(origins, observed, local, history, day, hours):
    """Sum exponentially decayed moments only as each horizon becomes observable."""
    n = len(origins)
    lead = np.arange(1,H+1)
    due = origins[:,None] + lead
    gap = history-local
    residual = observed[np.minimum(due, origins[-1])] - local
    # Each column is updated on its actual due time. Rows beyond the final
    # forecast origin are never placed in the time-indexed buffer.
    moments = np.zeros((origins[-1]-origins[0]+1, H, 4))
    rows, cols = np.where(due <= origins[-1])
    a,b = gap[rows,cols], residual[rows,cols]
    moments[due[rows,cols]-origins[0],cols] = np.stack(
        (a*b, a*a, np.abs(b), np.abs(b-a)), 1)
    decay = .5**(24/(day*hours))
    for i in range(1, len(moments)):
        moments[i] += decay*moments[i-1]
    return moments[origins-origins[0]]*(1-decay)


def discounted(w, day, local, hist, prior, hours=(2,12)):
    n = w.validation.sum()
    origins = w.origins[w.validation|w.test]
    moments = np.mean([rolling_stats(origins, w.filled, local, hist, day, h)
                       for h in hours], axis=0)
    strength = np.maximum(.5*np.mean((hist[:n]-local[:n])**2,0),1e-10)
    gate = np.clip((moments[n:,:,0]+strength*prior)/(moments[n:,:,1]+strength),0,1)
    return local[n:] + gate*(hist[n:]-local[n:]), gate, moments


def learned_prior(local, hist, risk, periodic, moments, truth, state=None):
    """A shared 6-hidden-unit gate. Fit on validation predictions only."""
    n = len(truth)
    lerr, herr = moments[:,:,2], moments[:,:,3]
    advantage = (lerr-herr)/(lerr+herr+1e-6)
    gap = hist-local
    amplitude = np.maximum(np.mean(np.abs(gap[:n]), axis=0),1e-5)
    x = np.stack([risk-.5, np.broadcast_to(periodic[:,None]-.5, risk.shape),
                  advantage, np.tanh(np.abs(gap)/amplitude),
                  np.broadcast_to(np.linspace(-1,1,H),risk.shape),np.ones_like(gap)],2)
    rng = np.random.default_rng(42)
    a = rng.normal(0,.3,(6,6))
    b = rng.normal(0,.1,6)
    bias = 1.
    for _ in range(80):
        hidden = np.tanh(x[:n]@a)
        g = 1/(1+np.exp(-(hidden@b+bias)))
        residual = local[:n]+g*gap[:n]-truth
        d = np.sign(residual)*gap[:n]/amplitude*g*(1-g)/(n*H)
        da = x[:n].reshape(-1,6).T@((d[:,:,None]*b*(1-hidden**2)).reshape(-1,6))
        db = hidden.reshape(-1,6).T@d.ravel()
        a -= 1.5*(da+.001*a)
        b -= 1.5*(db+.001*b)
        bias -= 1.5*d.sum()
    if state is not None:
        state['gate'] = a,b,bias,amplitude
    return 1/(1+np.exp(-(np.tanh(x[n:]@a)@b+bias)))


def fixed_prior(w, local, hist, risk=None):
    n = w.validation.sum()
    prior = []
    for h in range(H):
        r = np.zeros(len(hist)) if risk is None else risk[:,h]
        _, g = fuse(local[:,h], hist[:,h], w.target[w.validation,h], r, adaptive=risk is not None)
        prior.append(np.clip(g['center']+g['slope']*(.5-r[n:]),0,1))
    return np.stack(prior,1)


def old_feedback(w, local, history, prior):
    return np.stack([feedback(w.origins[w.validation|w.test],w.filled,h+1,w.validation.sum(),
                              local[:,h],history[:,h],prior[:,h])[0] for h in range(H)],1)


def candidates(w, day):
    held = w.validation|w.test
    n = w.validation.sum()
    p, risks, periodic, diag, timings = design(w, day)
    p.update(ridge=dense_ridge(w), persistence=np.repeat(w.recent[held,:1],H,axis=1),
             yesterday=w.paths[held,0], daily_mean=w.paths[held].mean(1),
             delta_mean=w.recent[held,:ANCHOR].mean(1)[:,None]+
                        (w.paths[held]-w.levels[held,:,None]).mean(1))
    local = p['local']
    results = {k:v[n:] for k,v in p.items()}
    for arm,hist in p.items():
        if arm == 'local':
            continue
        prior = fixed_prior(w,local,hist)
        corrected, g, moments = discounted(w,day,local,hist,prior)
        results[arm+'_online'] = corrected
        if arm not in risks:
            continue
        risk = risks[arm]
        if day == DAY and arm == 'multi':
            results['pilot'] = old_feedback(w,local,hist,fixed_prior(w,local,hist,risk))
        if arm not in ('shift','multi','context'):
            continue
        learned = learned_prior(local,hist,risk,periodic,moments,w.target[w.validation])
        results[arm+'_mlp'] = local[n:]+learned*(hist[n:]-local[n:])
        results[arm+'_full'], weight, _ = discounted(w,day,local,hist,learned)
        timings[arm+'_weight_mean'] = weight.mean()
        timings[arm+'_weight_std'] = weight.std()
        if arm == 'shift':
            for hours in (2,12):
                results['shift_'+str(hours)+'h'] = discounted(w,day,local,hist,prior,(hours,))[0]
            off = learned_prior(local,hist,risk,np.full_like(periodic,.5),
                                moments,w.target[w.validation])
            results['shift_no_period'] = discounted(w,day,local,hist,off)[0]
    return results, local, diag, timings
