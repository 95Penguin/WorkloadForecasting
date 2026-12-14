"""Fit and score the final model on synthetic data, with no files or downloads."""
import numpy as np
from experiments.paper.benchmark import run
from utils.datasets import Series, DAY


def main():
    rng = np.random.default_rng(2026)
    t = np.arange(15 * DAY)
    values = 100 + 25*np.sin(t * (2*np.pi / DAY)) + rng.normal(0,2,len(t))
    series = Series('Demo','synthetic',np.datetime64('2020-01-01'),values,((9,12,15),))
    rows = run((series,1,series.splits[0],DAY))
    print('Synthetic smoke test only. Test windows:', rows[0]['windows'])
    for row in rows:
        if row['method']=='v16' and row['protocol']=='warm':
            assert np.isfinite(row['zmae'])
            print('V16 seed',row['seed'],'zMAE',round(row['zmae'],6))


if __name__ == '__main__':
    main()
