"""Direct multi-step forecasting. Each forecast origin t observes x through t."""
from dataclasses import dataclass

import numpy as np

from utils.datasets import DAY, HORIZON

RECENT = 8
LONG = 24
ANCHOR = 3
DAYS_BACK = 3
PENALTIES = (1e-5, 1e-3, 1e-2, 1e-1)


@dataclass
class Windows:
    origins: np.ndarray
    recent: np.ndarray
    prefixes: np.ndarray
    levels: np.ndarray
    paths: np.ndarray
    target: np.ndarray
    ratio: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    scale: float
    mean: float
    history: np.ndarray
    filled: np.ndarray


def make_windows(values, split, day=DAY):
    train_end, validation_end, test_end = np.array(split) * day
    if not DAYS_BACK * day < train_end < validation_end < test_end <= len(values):
        raise ValueError(f"Invalid chronological split: {split}")
    mean = np.nanmean(values[:train_end])
    scale = np.nanstd(values[:train_end])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training data needs nonzero variance")
    y = (values - mean) / scale
    length = DAYS_BACK * day + LONG
    t = np.arange(length - 1, test_end - HORIZON)
    history = t[:, None] - np.arange(LONG)
    prior = t[:, None] - day * np.arange(1, DAYS_BACK + 1)
    prefixes = prior[:, :, None] - np.arange(LONG)
    anchors = prefixes[:, :, :ANCHOR]
    steps = np.arange(1, HORIZON + 1)
    trajectories = prior[:, :, None] + steps
    if np.any(trajectories.max(axis=(1, 2)) > t):
        raise ValueError("Historical paths extend past the forecast origin")
    recent = y[history]
    before = y[prefixes]
    levels = before[:, :, :ANCHOR].mean(axis=2)
    paths = y[trajectories]
    target = y[t[:, None] + steps]
    current_load = values[history[:, :ANCHOR]].mean(axis=1)
    past_load = values[anchors].mean(axis=2)
    epsilon = max(0.01 * mean, 1e-8)
    ratio = np.clip((current_load[:, None] + epsilon) / (past_load + epsilon), 0.5, 2.0)

    # The same complete 12-step targets and histories are required for every model.
    valid = np.isfinite(recent).all(axis=1) & np.isfinite(before).all(axis=(1, 2))
    valid &= np.isfinite(paths).all(axis=(1, 2)) & np.isfinite(target).all(axis=1)
    train = valid & (t + HORIZON < train_end)
    validation = valid & (t >= train_end) & (t + HORIZON < validation_end)
    test = valid & (t >= validation_end)
    if min(train.sum(), validation.sum(), test.sum()) == 0:
        raise ValueError("No complete windows in at least one partition")
    # Only the long dense input may contain gaps outside the matching windows.
    last = np.maximum.accumulate(np.where(np.isfinite(y), np.arange(len(y)), -1))
    filled = np.where(last >= 0, y[last], 0.)
    dense = np.lib.stride_tricks.sliding_window_view(filled, length)[:len(t)]
    return Windows(t, recent[:, :RECENT], before[:, :, :RECENT], levels, paths,
                   target, ratio, train, validation, test, scale, mean, dense, filled)


def robust_ridge(x, y, penalty):
    """Ridge initialization and four iterations of Huber-style reweighting."""
    regularizer = np.eye(x.shape[1]) * (penalty * len(x))
    regularizer[0, 0] = 0
    coefficients = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    for _ in range(4):
        error = np.abs(x @ coefficients - y)
        threshold = max(1.5 * np.median(error), 1e-5)
        weights = np.minimum(1.0, threshold / (error + 1e-8))
        weighted = x.T * weights[None, :]
        coefficients = np.linalg.solve(weighted @ x + regularizer, weighted @ y)
    return coefficients


