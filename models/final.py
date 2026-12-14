"""V16. Replay the same fitted ranker using both validation and test origins."""
import numpy as np
from .consistency import combine
from .guard_v16 import variants
from .variants_v12 import predict


def replay(t, y, base, paths, probability, day, cut, peak, cold=False):
    """Return test predictions, reference and validation-selected readout.

    Values including peak must be scaled by training statistics. The first cut
    rows are calibration origins. With cold=True validation still selects the
    branch, but its online statistics do not carry over into testing.
    """
    if not 0 < cut < len(t) or t[cut-1]+y.shape[1] >= t[cut]:
        raise ValueError('Calibration targets must precede test origins')

    def reduced(start, stop, name):
        sl = slice(start, stop)
        return predict(t[sl], y[sl], base[sl], probability[sl], paths[sl], day/4, name)

    names = ('no_level','no_change')
    choice = min(names, key=lambda k: abs(reduced(0,cut,k)-y[:cut]).mean())
    start = cut if cold else 0
    full = combine(t[start:], y[start:], base[start:], paths[start:],
                   probability[start:], day)[0][cut-start:]
    single = reduced(start, None, choice)[cut-start:]
    output = variants(t[cut:], y[cut:], full, single, day, peak)['v16']
    return output, full, choice
