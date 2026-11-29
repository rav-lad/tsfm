"""Local autoregression estimated from the visible series, guarded by two backtests."""
import numpy as np


def _forecast(history, horizon):
    n = len(history)
    if n < 48 or not np.isfinite(history).all():
        return None
    order = min(64, n // 8)
    center = np.median(history)
    x = history - center
    windows = np.lib.stride_tricks.sliding_window_view(x, order + 1)
    features, y = windows[:, :-1], windows[:, -1]
    gram = features.T @ features
    penalty = .01 * np.trace(gram) / order + 1e-9
    weights = np.linalg.solve(gram + penalty * np.eye(order), features.T @ y)
    path = np.r_[x[-order:], np.zeros(horizon)]
    limit = max(1e-8, 2 * np.max(np.abs(x)))
    for h in range(horizon):
        path[order + h] = np.clip(path[h:h + order] @ weights, -limit, limit)
    return path[order:] + center


def forecast(history, horizon):
    x = np.asarray(history, dtype=float)[-2048:]
    block = min(horizon, len(x) // 5)
    if block < 2:
        return None
    for end in (len(x) - block, len(x)):
        past, held = x[:end-block], x[end-block:end]
        pred = _forecast(past, block)
        if pred is None or not np.isfinite(held).all():
            return None
        err = np.mean(np.abs(pred - held))
        if err >= .6 * min(np.mean(np.abs(held - past[-1])), np.mean(np.abs(held - np.median(past)))):
            return None
    return _forecast(x, horizon)
