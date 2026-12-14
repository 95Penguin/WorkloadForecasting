"""Refit V16 directly from the input series. No historical prediction cache required."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from experiments.holdout_v13 import cohort, ROOT, jobs, np
from experiments.horizon_v8 import training, CONFIG
from experiments.study_v12 import probabilities
from experiments.study_v15 import scores, METRICS
from models.ranked_retrieval import candidates, train_one
from models.predictor import forecast
from models.final import replay
from utils.windows import make_windows
import torch
import pandas as pd

OUT = ROOT/'results/v16'
KEY = ['scope','dataset','series','fold','method']


def run(job):
    torch.set_num_threads(1)
    s, fold, split, day = job
    w = make_windows(s.values, split, day)
    val = w.origins[w.validation]
    mid = val[len(val)//2]
    tune = w.validation & (w.origins+12 < mid)
    use = (w.validation | w.test) & (w.origins >= mid)
    t, y = w.origins[use], w.target[use]
    cut = len(val)-len(val)//2
    base = forecast(w,tune,[w.history[:,-24:]])[0][len(val)//2:]
    xx, m, pp, target, scale, n = training(w,day)
    x, valid, paths, _ = candidates(w,day)
    peak = np.nanquantile(s.values[:split[0]*day],.9)
    rows = []
    for seed in CONFIG['seeds']:
        state, epoch, _ = train_one((xx,m), pp, target, scale, n, len(xx)-n, 2, 0., seed,
                                    CONFIG['epochs'], CONFIG['patience'])
        probability = probabilities(state,2,x[use],valid[use])
        for cold in (False,True):
            pred, full, branch = replay(t,y,base,paths[use],probability,day,cut,
                                        (peak-w.mean)/w.scale,cold)
            for method, q in [('v9',full),('v16',pred)]:
                rows.append(dict(scope='review' if s.dataset=='CGnew' else 'dev',
                    dataset='ChronoGraph' if day==48 else s.dataset, series=s.name,
                    fold=fold, method=method, seed=seed, protocol='cold' if cold else 'warm',
                    selected=branch, epoch=epoch, **scores(y[cut:],q,w.scale,w.mean,peak)))
    return rows


def check(d):
    prev = pd.read_csv(OUT/'runs.csv')
    index = KEY+['seed']
    ref = prev.query("scope in ['dev','review'] and method in ['v9','v16']").set_index(index)
    warm = d.query("protocol=='warm'").set_index(index)
    assert len(warm)==len(ref)==1890 and warm.index.is_unique
    np.testing.assert_allclose(warm[METRICS],ref.loc[warm.index,METRICS],rtol=1e-6,atol=1e-8)
    v13 = pd.read_csv(ROOT/'results/v13/verified/runs.csv').query("model=='v9' and protocol=='cold'")
    cols = ['series','fold','seed']
    a = d.query("method=='v9' and protocol=='cold'").set_index(cols)
    b = v13.set_index(cols)
    assert a.index.is_unique and b.index.is_unique and len(a)==len(b)==945
    np.testing.assert_allclose(a.zmae,b.loc[a.index].z_mae,rtol=1e-6,atol=1e-8)
    print('Verified warm and cold predictions by score against V16 and V13.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scope', choices=['core','all','review','complete'], default='core')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--verify',action='store_true',help='Compare complete run to local historical tables')
    args = parser.parse_args()
    if args.verify and args.scope != 'complete':
        parser.error('--verify requires --scope complete')
    tasks = list(jobs('core' if args.scope=='core' else 'all')) if args.scope!='review' else []
    if args.scope in ('review','complete'):
        tasks.extend(cohort())
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(pool.map(run,tasks),1):
            rows.extend(batch)
            if i%25==0: print(i,len(tasks),flush=True)
    d = pd.DataFrame(rows)
    assert len(d)==len(tasks)*12
    if args.verify:
        check(d)
    dest = OUT/args.scope
    dest.mkdir(parents=True,exist_ok=True)
    d.to_csv(dest/'runs.csv',index=False)
    folds = d.groupby(KEY+['protocol'],as_index=False)[METRICS].mean()
    folds.to_csv(dest/'folds.csv',index=False)
    means = folds.groupby(['scope','dataset','protocol','method'])[METRICS].mean()
    means.to_csv(dest/'means.csv')
    print(means[['zmae','zrmse','peak_under']].round(6))


if __name__=='__main__':
    main()
