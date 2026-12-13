# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Evaluate the full protocol. Fail on missing runs by default."""
import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from datasets import DAY, HORIZON, check_files, mqps, humas, micross
from forecast import make_windows
from run import NEURAL
from adaptive import candidates, external, fixed_prior, discounted

OUT = Path(__file__).resolve().parent/'results'/'v2'
NETS = NEURAL+('linear','cnn_mlp')
SEEDS = (42,7,2026)
MEASURES = ('z_mae','z_rmse','mae','rmse','mase','mape_pct','wape_pct','under_pct')


def write(name, rows):
    path = OUT/(name+'.csv')
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def evaluate(w, series, split, day):
    train = series.values[:split[0]*day]
    denominator = np.nanmean(np.abs(train[day:]-train[:-day]))
    y = w.target[w.test]*w.scale+w.mean
    high = y>np.nanquantile(train,.9)
    level = w.recent[:,:3].mean(1)
    volatility = np.abs(np.diff(w.recent,axis=1)).mean(1)
    shift = np.abs(level-np.median(w.levels,axis=1))
    def above(x,q):
        return x[w.test]>np.quantile(x[w.train],q)
    busy = above(volatility,.75)
    groups = dict(all=slice(None), future_peak=high, high_shift=above(shift,.75),
                  high_load=above(level,.9), volatile=busy, stable=~busy)
    for step in ([1,2,6,12] if day==48 else [3,6,12]):
        groups[f'lead_{step*1440//day}min']=(slice(None),step-1)

    def score(pred):
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError("Bad prediction")
        signed = y-(pred*w.scale+w.mean)
        for group,ix in groups.items():
            e = signed[ix]
            absolute, actual = np.abs(e), np.abs(y[ix])
            if group=='future_peak':
                windows = int(ix.any(axis=1).sum())
            else:
                windows = len(e)
            valid = actual>1e-8
            count = e.size
            ae = absolute.mean() if count else np.nan
            rmse = np.sqrt(np.mean(e**2)) if count else np.nan
            total = actual.sum()
            yield dict(group=group,windows=windows,points=count,nonzero=int(valid.sum()),
                z_mae=ae/w.scale, z_rmse=rmse/w.scale, mae=ae, rmse=rmse,
                mase=ae/denominator if denominator>1e-12 else np.nan,
                mape_pct=100*np.mean(absolute[valid]/actual[valid]) if valid.any() else np.nan,
                wape_pct=100*absolute.sum()/total if total>1e-8 else np.nan,
                under_pct=100*np.maximum(e,0).sum()/total if total>1e-8 else np.nan)
    return score


def summarize(records):
    # First pool folds within each seed, then report mean and sample SD across seeds.
    groups = defaultdict(lambda:defaultdict(list))
    for r in records:
        groups[r['dataset'],r['model'],r['group']][r['seed']].append(r)
    for (ds,model,group),seeds in groups.items():
        first = next(iter(seeds.values()))
        usable = [r for r in first if r['points']]
        if not usable:
            continue
        result = dict(dataset=ds,model=model,group=group,seeds=len(seeds),folds=len(usable),
                      folds_total=len(first),windows=sum(r['windows'] for r in usable),
                      points=sum(r['points'] for r in usable),min_windows=min(r['windows'] for r in usable))
        for metric in MEASURES:
            for pool in (False,True):
                vals = []
                for rr in seeds.values():
                    clean = [r for r in rr if r['points'] and np.isfinite(r[metric])]
                    if clean:
                        vals.append(np.average([r[metric] for r in clean],
                                               weights=[r['points'] if pool else 1 for r in clean]))
                key = ('weighted_' if pool else '')+metric
                result[key] = np.mean(vals) if vals else np.nan
                if not pool:
                    result[key+'_sd'] = np.std(vals,ddof=1) if len(vals)>1 else ''
        yield result


def evaluate_all(classical=False, reuse=False):
    check_files()
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'classical').mkdir(exist_ok=True)
    metrics,training,diagnostics,timing = [],[],[],[]
    for s in [*mqps(),*humas(),*micross(),*external()]:
        day = 48 if s.dataset=='ChronoGraph' else DAY
        for fold,split in enumerate(s.splits,1):
            key = f"{s.dataset}_{s.name}_{fold}"
            print(key,flush=True)
            info = dict(dataset=s.dataset,series=s.name,fold=fold)
            w = make_windows(s.values,split,day)
            score = evaluate(w,s,split,day)
            held = w.validation|w.test
            cache = OUT/'classical'/(key+'.npz')
            if reuse:
                with np.load(cache) as saved:
                    np.testing.assert_array_equal(saved['origins'],w.origins[held])
                    local = saved['local_held']
                    out = {k:saved[k] for k in saved.files if k not in ('local_held','origins')}
            else:
                start = perf_counter()
                out, local, diag, times = candidates(w,day)
                timing.append(dict(**info,experiment_seconds=perf_counter()-start,**times))
                diagnostics.extend({**info,**d} for d in diag)
                tmp = cache.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**out,local_held=local,origins=w.origins[held])
                tmp.replace(cache)
            def add(name, pred, seed='fixed'):
                metrics.extend(dict(**info,model=name,seed=seed,**r) for r in score(pred))
            for model,pred in out.items():
                add(model,pred)
            if classical or day!=DAY:
                continue
            for name in NETS:
                for seed in SEEDS:
                    with np.load(OUT/'cache'/f'{key}_{name}_{seed}.npz') as f:
                        np.testing.assert_array_equal(f['origins'],w.origins[held])
                        np.testing.assert_array_equal(f['split'],split)
                        assert f['seed']==seed
                        hist = np.concatenate([f['val'],f['pred']]).astype(float)
                        np.testing.assert_allclose(np.mean(abs(f['val']-w.target[w.validation])),
                                                   f['val_mae'],rtol=1e-5)
                        training.append(dict(**info,model=name,**{k:f[k].item() for k in f.files
                                          if k not in ('origins','val','pred','split')}))
                        add(name,f['pred'].astype(float),seed)
                    prior = fixed_prior(w,local,hist)
                    adj = discounted(w,day,local,hist,prior)[0]
                    add(name+'_online',adj,seed)
    prefix = 'classical_' if classical else ''
    write(prefix+'metrics',metrics)
    write(prefix+'summary',list(summarize(metrics)))
    if timing:
        write('matching_diagnostics',diagnostics)
        write('timing',timing)
    if training:
        write('training',training)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--classical',action='store_true')
    parser.add_argument('--reuse',action='store_true',help='Reuse same-version classical cache')
    a = parser.parse_args()
    evaluate_all(a.classical,a.reuse)
