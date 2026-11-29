"""Fit and validate harmonic extrapolation using only the observed context."""
import numpy as np


def fit_harmonics(history, horizon):
    x = np.asarray(history, dtype=float)
    n = len(x)
    t = np.arange(n)
    visible = np.isfinite(x)
    if n < 32 or visible.sum() < .8 * n:
        return None
    filled = np.interp(t, t[visible], x[visible])
    centered = filled - np.mean(filled)
    fft_size = 4 * n
    power = np.abs(np.fft.rfft(centered * np.hanning(n), n=fft_size))
    peaks = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    peaks = peaks[(peaks >= 12) & (power[peaks] >= .08 * power.max())]
    if not len(peaks):
        return None
    peaks = peaks[np.argsort(power[peaks])[-6:]]
    phase = 2 * np.pi * np.outer(np.arange(n + horizon), peaks / fft_size)
    design = np.column_stack((np.ones(n + horizon), np.cos(phase), np.sin(phase)))
    coeff = np.linalg.lstsq(design[:n][visible], x[visible], rcond=None)[0]
    return design[n:] @ coeff


def forecast(history, horizon):
    # Reserve two adjacent past blocks. Require a predictable oscillation in both.
    x = np.asarray(history, dtype=float)[-2048:]
    block = min(horizon, len(x) // 5)
    if block < 4:
        return None
    for end in (len(x) - block, len(x)):
        past, held = x[:end-block], x[end-block:end]
        pred = fit_harmonics(past, block)
        seen = np.isfinite(held)
        if pred is None or seen.sum() < block / 2:
            return None
        error = np.mean(np.abs(held[seen] - pred[seen]))
        deviation = np.mean(np.abs(held[seen] - np.nanmedian(past)))
        if error >= .40 * deviation:
            return None
    return fit_harmonics(x, horizon)
