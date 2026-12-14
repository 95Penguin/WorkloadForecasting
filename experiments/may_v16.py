"""Score the May warm-up interval separately without changing the V15 caches."""
from experiments.cache_v15 import (cohort, jobs, key, OUT as OLD, ROOT, FILE, SEEDS, CONFIG,
    np, torch, setup, training, candidates, bank, train_one, probabilities, combine,
    predict, ProcessPoolExecutor, replace)
import argparse

OUT = ROOT/'results/v16'


def run(task):
    job, values = task
    name = key(job)
    torch.set_num_threads(1)
    s, i, _, day = job
    np.testing.assert_allclose(values[:4800], s.values, rtol=1e-12, atol=1e-12)
    values[:4800] = s.values
    w, t, y, cut, b = setup((replace(s, values=values), i, (60, 80, 168), day))
    xx, m, pp, target, scale, n = training(w, day)
    scales = candidates(w, day)[-1]
    keep = ((t+12 < 4800) | ((t >= 4800) & (t+12 < 120*48)) |
            ((t >= 132*48) & (t+12 < 148*48)) | (t >= 148*48))
    t, y, b = t[keep], y[keep], b[keep]
    may = (t >= 132*48) & (t+12 < 148*48)
    assert may.sum() == 756 and min(t[may])-7*48-7 >= 5967
    _, _, x, mask, paths = bank(w.filled, t, day, scales)
    result = dict(may_y=y[may], may_t=t[may], scale=w.scale, mean=w.mean, day=day,
                  peak=np.quantile(values[:60*day], .9))
    with np.load(OLD/'cache'/(name+'.npz')) as old:
        for seed in SEEDS:
            state, _, _ = train_one((xx,m),pp,target,scale,n,len(xx)-n,2,0.,seed,
                                    CONFIG['epochs'], CONFIG['patience'])
            p = probabilities(state, 2, x, mask)
            a = combine(t,y,b,paths,p,day)[0]
            choice = str(old[f'choice_{seed}'])
            single = predict(t,y,b,p,paths,day/4,choice)
            for tag, q in [('v9',a), ('select',single)]:
                np.testing.assert_allclose(q[t>=148*48],old[f'late_{tag}_{seed}'],rtol=1e-6,atol=1e-8)
                result[f'may_{tag}_{seed}'] = q[may]
    np.savez(OUT/'may_cache'/(name+'.npz'),**result)
    return name


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    (OUT/'may_cache').mkdir(exist_ok=True, parents=True)
    with np.load(FILE) as z:
        d = dict(zip(z['series'].tolist(),z['values']))
    tasks = [j for j in jobs('all') if j[3]==48] + list(cohort())
    assert len(tasks) == len(d) == 290
    with ProcessPoolExecutor(args.workers) as pool:
        for i, name in enumerate(pool.map(run,[(j,d[j[0].name]) for j in tasks]),1):
            print(i,name,flush=True)
