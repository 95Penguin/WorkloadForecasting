"""One scale, one candidate per day. Selection sees prefixes only."""
import numpy as np


def retrieve(w, day, days=7, mode='shape'):
    if mode not in ('shape', 'raw', 'equal') or days < 1:
        raise ValueError('Invalid matching specification')
    horizon = w.target.shape[1]
    if day <= horizon:
        raise ValueError('Historical continuation must be fully observed')
    t = w.origins
    end = t[:, None] - day * np.arange(1, days+1)
    size = 8
    valid = end >= size-1
    if not valid.any(1).all():
        raise ValueError('Need at least one complete historical day')
    # Clip only for safe indexing. Unavailable days receive exactly zero mass.
    past = w.filled[np.maximum(end[..., None]-np.arange(size), 0)]
    level = past[..., :3].mean(2)
    future = w.filled[np.maximum(end[..., None]+np.arange(1,horizon+1), 0)]
    changes = future-level[..., None]
    query = w.recent[:, None, :size]
    diff = past-query
    if mode == 'shape':
        diff -= level[..., None]-query[..., :3].mean(2, keepdims=True)
    dist = np.abs(diff).mean(2)
    scale = max(1e-6, np.median(dist[valid & w.train[:, None]]))
    cost = np.where(valid, 0. if mode == 'equal' else dist/scale, np.inf)
    weights = np.exp(cost.min(1, keepdims=True)-cost)
    weights /= weights.sum(1, keepdims=True)
    delta = (weights[..., None]*changes).sum(1)
    spread = np.sqrt((weights[..., None]*(changes-delta[:,None])**2).sum(1))
    return delta, spread, weights
