"""Direct multi-step forecasting. Each forecast origin t observes x through t."""
from dataclasses import dataclass

import numpy as np

from datasets import DAY, HORIZON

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


def predict_step(windows, features, step, *, with_validation=False, coefficients=None):
    """Choose regularization by validation MAE separately for each lead time."""
    training, validation = windows.train, windows.validation
    x = np.column_stack((np.ones(len(windows.origins)), windows.recent, *features))
    target = windows.target[:, step]
    train_x, train_y = x[training], target[training]
    val_x, val_y = x[validation], target[validation]
    best_mae = np.inf
    for penalty in PENALTIES:
        coef = robust_ridge(train_x, train_y, penalty)
        mae = np.abs(val_x @ coef - val_y).mean()
        if mae < best_mae:
            best_mae = mae
            best_coef = coef
    mask = windows.validation | windows.test if with_validation else windows.test
    if coefficients is not None:
        coefficients.append(best_coef)
    return x[mask] @ best_coef


def shape_weights(windows, *, centered=True):
    """Compare 40-minute prefixes, optionally removing each local level."""
    now, prior = windows.recent, windows.prefixes
    if centered:
        now = now - now[:, :ANCHOR].mean(axis=1, keepdims=True)
        prior = prior - windows.levels[:, :, None]
    distances = np.abs(prior - now[:, None, :]).mean(axis=2)
    bandwidth = max(np.median(distances[windows.train]), 1e-6)
    scores = np.exp(-(distances - distances.min(axis=1, keepdims=True)) / bandwidth)
    return scores / scores.sum(axis=1, keepdims=True)


def forecast(windows):
    """Historical day k is paired with its own 15-minute pre-forecast level."""
    paths = windows.paths
    levels = windows.levels
    full_path = paths.reshape(len(paths), -1)
    changes = paths - levels[:, :, None]
    change_path = changes.reshape(len(paths), -1)
    # The interaction lets the coefficient of each day's increment depend on
    # the current-to-historical load ratio, separately for each lead time.
    interactions = changes * (windows.ratio[:, :, None] - 1)
    context = (full_path, levels, windows.prefixes.reshape(len(paths), -1))
    # Zero contribution for three equally similar prefixes. All context models
    # have access to the same measurements, including the 3 historical prefixes.
    matched = changes * (DAYS_BACK * shape_weights(windows)[:, :, None] - 1)
    raw_weights = shape_weights(windows, centered=False)
    raw_match = changes * (DAYS_BACK * raw_weights[:, :, None] - 1)
    predictions = {
        "persistence": np.repeat(windows.recent[windows.test, :1], HORIZON, axis=1),
        "yesterday": paths[windows.test, 0],
    }
    for step in range(HORIZON):
        same_time = paths[:, :, step]
        calibrate = interactions[:, :, step]
        match = matched[:, :, step]
        designs = {
            "recent": (),
            "same_time": (same_time,),
            "paired": (same_time, levels),
            "raw_path": (full_path,),
            "paired_path": (full_path, levels),
            "change_path": (change_path,),
            "calibrated_change": (change_path, calibrate),
            "calibrated_pair": (full_path, levels, calibrate),
            "context": context,
            "context_calibrated": (*context, calibrate),
            "context_raw_match": (*context, raw_match[:, :, step]),
            "context_matched": (*context, match),
            "context_both": (*context, match, calibrate),
        }
        for name, features in designs.items():
            if step == 0:
                predictions[name] = np.empty((windows.test.sum(), HORIZON))
            predictions[name][:, step] = predict_step(windows, features, step)
    return predictions
