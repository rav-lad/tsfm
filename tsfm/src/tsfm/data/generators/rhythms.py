"""G12 — stochastic rhythms and multi-scale signals (roadmap §7.5, TempoPFN-inspired).

Complex but learnable temporal structure (our own parameterization):

    fm_am        : oscillator whose frequency drifts (OU on log-frequency) and whose
                   amplitude is modulated (log-OU), with a non-sinusoidal waveform
    bursty       : pulses at renewal times with gamma inter-arrivals around a period
                   (irregular rhythm), random heights / widths, on a low-noise base
    hierarchical : a fast cycle modulated by one or two slower cycles, each with phase drift
    long_memory  : fractional Gaussian noise (Hurst 0.6-0.95, spectral synthesis) integrated
                   or not, plus a weak rhythm
    multiscale   : sum of AR(1) components at several time scales (correlated noise)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .base import Generator, choose, log_uniform

KINDS = {"fm_am": 0.25, "bursty": 0.2, "hierarchical": 0.2, "long_memory": 0.15, "multiscale": 0.2}


def _ou(rng: np.random.Generator, n: int, tau: float, sd: float) -> np.ndarray:
    """Stationary OU path (AR(1) with time constant tau), std ``sd``."""
    a = np.exp(-1.0 / tau)
    return lfilter([1.0], [1.0, -a], rng.standard_normal(n) * sd * np.sqrt(1 - a * a))


def _wave(rng: np.random.Generator, phase: np.ndarray) -> np.ndarray:
    K = int(rng.integers(1, 4))
    w = sum(rng.normal(0, 1.0 / k) * np.sin(k * phase + rng.uniform(0, 2 * np.pi)) for k in range(1, K + 1))
    s = float(np.std(w))
    return w / s if s > 1e-12 else np.sin(phase)


def fgn(rng: np.random.Generator, n: int, hurst: float) -> np.ndarray:
    """Approximate fractional Gaussian noise by spectral synthesis (power ~ f^(1 - 2H))."""
    m = 2 * n
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** ((1 - 2 * hurst) / 2)
    spec = amp * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    x = np.fft.irfft(spec, m)[:n]
    s = float(x.std())
    return x / s if s > 1e-12 else x


class RhythmsGenerator(Generator):
    family = "rhythms"
    version = "0.1.0"

    def _sample(self, rng, length, context_length):
        n = length
        kind = choose(rng, self.params.get("kinds", KINDS))
        t = np.arange(n)
        P, _ = self.period(rng, context_length)
        info: dict = {"period": P}
        if kind == "fm_am":
            logf = np.log(2 * np.pi / P) + _ou(rng, n, log_uniform(rng, 2 * P, 20 * P), log_uniform(rng, 0.02, 0.2))
            phase = np.cumsum(np.exp(logf))
            amp = np.exp(_ou(rng, n, log_uniform(rng, P, 10 * P), log_uniform(rng, 0.05, 0.6)))
            y = amp * _wave(rng, phase) + 0.2 * rng.standard_normal(n) * log_uniform(rng, 0.1, 1.0)
        elif kind == "bursty":
            shape = log_uniform(rng, 3.0, 50.0)  # high shape = regular rhythm
            gaps = rng.gamma(shape, P / shape, int(3 * n / P) + 3)
            times = np.cumsum(gaps) - rng.uniform(0, P)
            width = log_uniform(rng, 0.03, 0.3) * P
            heights = np.exp(rng.normal(0, log_uniform(rng, 0.05, 0.6), len(times)))
            y = np.zeros(n)
            for c, h in zip(times[(times > -3 * width) & (times < n + 3 * width)], heights):
                lo, hi = max(0, int(c - 4 * width)), min(n, int(c + 4 * width) + 1)
                y[lo:hi] += h * np.exp(-0.5 * ((t[lo:hi] - c) / width) ** 2)
            y = y + 0.05 * rng.standard_normal(n) * log_uniform(rng, 0.2, 2.0)
            info.update(gamma_shape=shape, width=width)
        elif kind == "hierarchical":
            y = np.ones(n)
            per = P
            for level in range(int(rng.integers(2, 4))):
                phase = 2 * np.pi * t / per + np.cumsum(_ou(rng, n, 5 * per, 0.01))
                y = y * (1 + rng.uniform(0.2, 0.9) * _wave(rng, phase) / 3) if level else _wave(rng, phase)
                per *= rng.uniform(3.0, 12.0)
            y = y + 0.1 * rng.standard_normal(n)
        elif kind == "long_memory":
            h = float(rng.uniform(0.6, 0.95))
            x = fgn(rng, n, h)
            if rng.random() < 0.4:
                x = np.cumsum(x) / np.sqrt(n)
            y = x + rng.uniform(0.0, 0.5) * np.sin(2 * np.pi * t / P + rng.uniform(0, 2 * np.pi))
            info["hurst"] = h
        else:  # multiscale
            scales = sorted(log_uniform(rng, 2.0, max(4.0, 0.5 * context_length)) for _ in range(int(rng.integers(2, 5))))
            y = sum(_ou(rng, n, tau, log_uniform(rng, 0.2, 1.0)) for tau in scales)
            info["time_scales"] = scales
        y = float(rng.normal(0, 3)) + log_uniform(rng, 0.3, 5.0) * y
        meta = {"kind": kind, "components": [kind], "predictability_hint": "medium", "latent_parameters": info}
        return y, meta
