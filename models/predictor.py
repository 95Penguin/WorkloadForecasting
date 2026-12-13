"""Two direct, robust linear forecasters. Only the second has historical features."""
import numpy as np
from utils.windows import PENALTIES, robust_ridge


def forecast(w, tune, features):
    x = np.column_stack([np.ones(len(w.origins)), *features])
    held = w.validation | w.test
    output = np.empty((held.sum(), w.target.shape[1]))
    penalties = []
    train, val = x[w.train], x[tune]
    for h, y in enumerate(w.target.T):
        candidates = np.stack([robust_ridge(train,y[w.train],p) for p in PENALTIES])
        error = np.abs(val @ candidates.T-y[tune,None]).mean(0)
        j = error.argmin()
        output[:,h] = x[held] @ candidates[j]
        penalties.append(PENALTIES[j])
    return output, penalties
