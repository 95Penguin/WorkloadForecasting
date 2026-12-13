"""Scale-specific transfer features and horizon-wise, validation-calibrated fusion."""
import numpy as np

from datasets import DAY, HORIZON
from forecast import ANCHOR, DAYS_BACK, LONG, PENALTIES, RECENT, predict_step

SCALES = (3, RECENT, LONG)


def matching_inputs(w):
    # Newest observation first, identical measured histories for all ablations.
    index = -1 - np.arange(LONG)
    now = w.history[:, index]
    days = w.history[:, index[None, :] - DAY * np.arange(1, DAYS_BACK + 1)[:, None]]
    return now, days


def match(w, now, days, length):
    level = now[:, :ANCHOR].mean(axis=1)
    diff = (days[:, :, :length] - w.levels[:, :, None]
            - (now[:, :length] - level[:, None])[:, None, :])
    distances = np.abs(diff).mean(axis=2)
    bandwidth = max(np.median(distances[w.train]), 1e-6)
    scaled = distances / bandwidth
    closest = scaled.min(axis=1)
    weights = np.exp(closest[:, None] - scaled)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights, closest


def percentile(values, train):
    reference = np.sort(values[train])
    return np.searchsorted(reference, values, side="left") / len(reference)


def uncertainty(w, matches, change):
    # Absolute mismatch and cross-day disagreement, both known at origin.
    # Unweighted dispersion prevents one softmax winner masking disagreement.
    mismatch = np.mean([m[1] for m in matches], axis=0)
    spread = np.std(change, axis=1)
    return .5 * (percentile(mismatch, w.train) + percentile(spread, w.train))


def fuse(local, history, truth, risk, *, adaptive):
    """First len(truth) forecasts are validation. No test labels accepted."""
    n = len(truth)
    delta = history - local
    # Include pure experts and fixed blends even in the adaptive search.
    choices = [(p, 0.) for p in np.linspace(0, 1, 11)]
    if adaptive:
        choices.extend((p, s) for s in (.5, 1., 2.) for p in (.25, .5, .75, 1.))

    def weight(p, s, r):
        return np.clip(p + s * (.5 - r), 0., 1.)

    def score(params):
        g = weight(*params, risk[:n])
        return np.abs(local[:n] + g * delta[:n] - truth).mean()

    center, slope = min(choices, key=score)
    g = weight(center, slope, risk[n:])
    return local[n:] + g * delta[n:], dict(
        center=center, slope=slope, history_weight=g.mean(), weight_std=g.std(),
        prior_validation_z_mae=score((center, slope)))


def feedback(origins, observed, lead, n_val, local, history, prior):
    """Update only with labels already observed at t. Use a 12-hour prior.

    Minimize recent squared error plus a quadratic penalty for moving away
    from the validation gate. Each step uses the preceding 24 clock hours.
    """
    times = origins[n_val:]
    due = origins + lead
    left = np.searchsorted(due, times - DAY, side="right")
    right = np.searchsorted(due, times, side="right")
    # Truncate before indexing. No access to outcomes after the last origin.
    count = right[-1]
    gap = history - local
    residual = observed[due[:count]] - local[:count]
    strength = max((DAY / 2) * np.mean(gap[:n_val] ** 2), 1e-10)

    def recent_sum(x):
        cum = np.concatenate(([0.], np.cumsum(x)))
        return cum[right] - cum[left]

    cross = recent_sum(residual * gap[:count])
    energy = recent_sum(gap[:count] ** 2)
    g = np.clip((cross + strength * prior) / (energy + strength), 0., 1.)
    return local[n_val:] + g * gap[n_val:], g


def ridge(w):
    """Ordinary multi-output ridge on the same dense history as NLinear."""
    x = w.history[w.train]
    y = w.target[w.train]
    xm, ym = x.mean(0), y.mean(0)
    x, y = x - xm, y - ym
    gram = x.T @ x
    rhs = x.T @ y
    coefs = [np.linalg.solve(gram + p * len(x) * np.eye(len(gram)), rhs) for p in PENALTIES]
    errors = [np.abs((w.history[w.validation] - xm) @ c + ym - w.target[w.validation]).mean(0)
              for c in coefs]
    selected = np.argmin(errors, axis=0)
    coef = np.column_stack([coefs[i][:, h] for h, i in enumerate(selected)])
    return (w.history[w.test] - xm) @ coef + ym


def improved(w):
    now, days = matching_inputs(w)
    matches = {s: match(w, now, days, s) for s in SCALES}
    local_inputs = (now[:, RECENT:],)
    context = (*local_inputs, days.reshape(len(now), -1), w.levels, w.paths.reshape(len(now), -1))
    out = {"ridge": ridge(w)}
    gates = []
    held = w.validation | w.test
    n = w.validation.sum()
    for h in range(HORIZON):
        change = w.paths[:, :, h] - w.levels
        features = {s: (DAYS_BACK * pair[0] - 1.) * change for s, pair in matches.items()}
        designs = {"local_120": local_inputs, "context_120": context,
                   "single_match": (*context, features[RECENT]),
                   "multi_match": (*context, *features.values())}
        forecasts = {name: predict_step(w, inputs, h, with_validation=True)
                     for name, inputs in designs.items()}
        values = {name: pred[n:] for name, pred in forecasts.items()}
        for label, scales in (("context", []), ("single", [RECENT]), ("multi", SCALES)):
            history = forecasts[label+"_match" if scales else "context_120"]
            risk = (uncertainty(w, [matches[s] for s in scales], change)[held]
                    if scales else np.zeros(held.sum()))
            for adaptive in ((False, True) if scales else (False,)):
                name = label + ("_reliable" if adaptive else "_fixed")
                values[name], details = fuse(forecasts["local_120"], history,
                                             w.target[w.validation, h], risk, adaptive=adaptive)
                gates.append(dict(model=name, minutes=(h+1)*5, **details))
                prior = np.clip(details["center"] + details["slope"] * (.5 - risk[n:]), 0., 1.)
                online = name + "_feedback"
                values[online], g = feedback(w.origins[held], w.filled, h+1, n,
                                              forecasts["local_120"], history, prior)
                gates.append({**details, "model": online, "minutes": (h+1)*5,
                              "history_weight": g.mean(), "weight_std": g.std()})
        for name, value in values.items():
            if h == 0:
                out[name] = np.empty((w.test.sum(), HORIZON))
            out[name][:, h] = value
    return out, gates
