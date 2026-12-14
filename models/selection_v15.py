"""Mix two frozen predictors using delayed absolute errors. No trainable gate."""
import numpy as np
from .calibration import matured


def predictions(t, y, full, single, day, trust, peak):
    """All trajectories use the same z scale. Peak is a training-only threshold."""
    if (not all(z.shape == y.shape for z in (full, single, trust)) or
            len(y) != len(t) or day <= 0 or np.max(abs(trust)) > 1.000001):
        raise ValueError('Incompatible forecasts or dispersion score')
    decay = .5**(4/day)
    def past(x):
        return matured(t, x, decay).sum(axis=1, keepdims=True)
    def mix(weight):
        return full + weight*(single-full)
    def protect(forecast):
        # Activation uses predicted levels, never target-defined peak masks.
        higher = np.maximum(full, single)
        return forecast + .25*np.where(higher > peak, higher-forecast, 0.)
    ea, eb = abs(y-full), abs(y-single)
    gain = past(ea-eb)
    gap = past(abs(full-single))
    share = .5 + .5*np.clip(gain/(gap+1e-10), -1., 1.)
    # Reweight the odds of retaining the extra historical readout.
    tilted = share/(share+(1.-share)*np.exp(trust))
    simple = .5 + .5*gain/(past(ea+eb)+1e-10)
    return dict(v9=full, select=single, fixed25=mix(.25), fixed75=mix(.75),
                A=mix(.5), B=mix(share), C=mix(tilted), D=protect(mix(tilted)),
                E=mix(simple), B_guard=protect(mix(share)))
