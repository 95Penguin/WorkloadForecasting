"""Diagnostic: select one historical reference per service on validation only."""
import numpy as np
from .calibration import matured, ratio


def combine(times, actual, local, history, day):
    """One six-hour discounted, per-lead least-squares correction."""
    d = history-local
    decay = .5**(4/day)
    gain = ratio(matured(times,d*(actual-local),decay), matured(times,d*d,decay))
    return local + gain*d


def select(times, actual, local, references, cut, day):
    """Score chronological validation predictions. Freeze the winning reference."""
    if times[cut-1]+local.shape[1] >= times[cut]:
        raise ValueError('Overlapping calibration and test targets')
    scores = {}
    for name, path in references.items():
        p = combine(times[:cut],actual[:cut],local[:cut],path[:cut],day)
        scores[name] = float(np.abs(p-actual[:cut]).mean())
    choice = min(scores,key=scores.get)
    return choice, scores
