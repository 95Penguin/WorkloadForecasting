"""Parameter-free correction to the feedback prior, shared across forecast leads."""
import numpy as np
from .calibration import matured
from .transfer import weights


def read_refs(p,paths):
    # Use V5 contraction order when the ranking does not vary across leads.
    # After the first label arrives, multiple simplex edges may fit equally well.
    if p.shape[-1]==1 or np.all(p==p[...,:1]):
        return np.einsum('ntd,ntdh->tnh',p[...,0].copy(),paths)
    return np.einsum('ntdh,ntdh->tnh',p,paths)


def combine(t, actual, base, paths, prob, day):
    """Return forecast and weights in order local, absolute, change.

    paths: [time, 2, candidates, leads], prob: [time, 2, candidates] or
    [time, 2, candidates, leads]. Feedback uses only labels that have arrived.
    """
    p = prob[..., None] if prob.ndim == 3 else prob
    if p.ndim != 4 or p.shape[:3] != paths.shape[:3] or p.shape[3] not in (1,paths.shape[3]):
        raise ValueError('Bad retrieval dimensions')
    if np.any(p < 0) or not np.allclose(p.sum(2), 1., atol=2e-6):
        raise ValueError('Expected probability weights')
    decay = .5**(4/day)
    refs = read_refs(p,paths).transpose(1,0,2)
    sd = np.sqrt((p*(paths-refs[:,:,None])**2).sum(2)).transpose(0,2,1)
    count = matured(t, np.ones_like(actual), decay)
    local = matured(t, abs(actual-base), decay) / np.maximum(count, 1e-12)
    tilt = (local[...,None]-sd) / (local[...,None]+sd+1e-8)
    tilt[count == 0] = 0.
    u,v = weights(t, actual, base, refs[:,0], refs[:,1], decay)
    w = np.stack((np.maximum(0.,1-u-v),u,v),axis=-1)
    w[...,1:] *= np.exp(tilt)
    w /= w.sum(-1,keepdims=True)
    pred = base + w[...,1]*(refs[:,0]-base) + w[...,2]*(refs[:,1]-base)
    return pred, w
