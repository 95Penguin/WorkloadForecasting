"""The primary two-predictor model plus optional paired controls."""
import numpy as np
from .predictor import forecast
from .historical_matching import retrieve
from .calibration import calibrate


def run(w, day, ablate=False):
    held = w.validation | w.test
    times = w.origins[held]
    n = int(w.validation.sum())
    start = n//2
    tune = w.validation & (w.origins+w.target.shape[1] < times[start])
    if not tune.any():
        raise ValueError('Not enough validation targets for tuning')
    local = w.history[:,-24:]
    context = [local,w.prefixes.reshape(len(local),-1),w.paths.reshape(len(local),-1)]
    b, pb = forecast(w,tune,[local])
    delta, spread, _ = retrieve(w,day)
    m, pm = forecast(w,tune,context+[delta])
    high = spread > np.median(spread[w.train],axis=0)
    weights, eta = calibrate(times[start:],w.target[held][start:],b[start:],m[start:],
                             high[held][start:],n-start,day)
    preds = {name:b[n:]+g*(m[n:]-b[n:]) for name,g in weights.items()}
    preds.update(local=b[n:], matched=m[n:])
    if ablate:
        preds['context'] = forecast(w,tune,context)[0][n:]
        for name,days,mode in [('three_days',3,'shape'), ('uniform',7,'equal'), ('raw',7,'raw')]:
            feature = retrieve(w,day,days,mode)[0]
            preds[name] = forecast(w,tune,context+[feature])[0][n:]
        preds['yesterday'] = w.paths[w.test,0]
    return preds, dict(gate=weights['conditional'],high=high[w.test],eta=eta,
                       local_penalty=pb,matched_penalty=pm)
