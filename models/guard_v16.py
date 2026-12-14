"""Conservative, direction-specific correction to the frozen V9 forecast."""
import numpy as np
from models.calibration import matured


def variants(t, y, full, single, day, peak):
    """Forecast batches in training-standardized units. t is the origin index."""
    if (len(t) == 0 or day <= 0 or y.ndim != 2 or len(t) != len(y)
            or full.shape != y.shape or single.shape != y.shape
            or not np.isfinite(peak)
            or not all(np.isfinite(a).all() for a in (y, full, single))):
        raise ValueError('Expected matching finite trajectories and a training threshold')
    decay = .5 ** (4/day)

    def past(a):
        return matured(t, a, decay).sum(1, keepdims=True)

    change = single - full
    error = abs(y-full)
    gain = error - abs(y-single)
    shortage = (np.maximum(y-single, 0) - np.maximum(y-full, 0)) * (y > peak)
    count = past(np.ones_like(error))
    scale = past(error) / np.maximum(count, 1e-12)
    trust = 1 / (1 + scale**2)

    def weights(mask):
        gap = past(abs(change)*mask)
        reward = past(gain*mask)
        risk = past(shortage*mask)
        def positive(value):
            return np.clip(value / np.maximum(gap, 1e-12), 0., 1.)
        return positive(reward-risk), positive(reward)

    up = change > 0
    higher, plain_up = weights(up)
    lower, plain_down = weights(~up)
    share = np.where(up, higher, lower)
    common, _ = weights(1)
    return {
        'v16': full + trust*share*change,
        'no_shrink': full + share*change,
        'no_peak': full + trust*np.where(up, plain_up, plain_down)*change,
        'no_direction': full + trust*common*change,
    }
