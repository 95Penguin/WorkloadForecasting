"""Scoring protocol shared with the v2/v3 results."""
import numpy as np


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


