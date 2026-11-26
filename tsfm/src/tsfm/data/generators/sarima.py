"""G9 — SARIMA / SARIMA-2 processes with stochastic seasonality (roadmap §7.2).

Inspired by "Zero-shot forecasting by simulation alone" (SarSim): seasonal ARIMA
processes whose seasonal pattern evolves from cycle to cycle instead of repeating
(seasonal differencing integrates the innovations at lag s), non-Gaussian innovations,
and "SARIMA-2" compositions of two processes with different periods. This is our own
parameterization from the roadmap description, not a reproduction of the paper's priors.

    base   : y = a / sd(a) + g * S
             a : ARIMA(p, d, q), non-Gaussian innovations
             S : stochastic seasonality of period s, unit scale; g ~ log-U(0.3, 5) its strength
                 D = 1: S_t = S_{t-s} + r * smooth(e)_t from a smooth initial profile (the
                        seasonal-random-walk part of a SARIMA, with innovations smoothed along
                        the cycle so the pattern drifts instead of turning into noise)
                 D = 0: seasonal AR(P) at lag s around the profile, with a seasonal MA(Q)
    single : y = base
    add    : y = base + w * z(second)               z = standardized second process
    mult   : y = (base + level) * (1 + omega * tanh(z(second)))

A plain SARIMA with D = 1 makes every phase an independent random walk, which looks like
growing noise and hides the season; splitting the ARIMA and seasonal parts keeps the
pattern visible while it evolves. Seasonal filters run block by block (one numpy op per
cycle), so long periods (5-minute data: s = 288 / 2016) stay cheap.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .autoregressive import pacf_to_ar
from .base import Generator, choose, log_uniform

KINDS = {"single": 0.5, "additive": 0.25, "multiplicative": 0.25}
INNOVATIONS = {"gaussian": 0.45, "student_t": 0.25, "laplace": 0.15, "skewed": 0.15}
MAX_SEASONAL_LAGS = 2


def innovations(rng: np.random.Generator, n: int, kind: str) -> tuple[np.ndarray, dict]:
    """Unit-variance innovations."""
    info: dict = {"innovations": kind}
    if kind == "gaussian":
        e = rng.standard_normal(n)
    elif kind == "student_t":
        df = float(rng.uniform(2.5, 8.0))
        e = rng.standard_t(df, n) / np.sqrt(df / (df - 2.0))
        info["df"] = df
    elif kind == "laplace":
        e = rng.laplace(0.0, 1.0 / np.sqrt(2.0), n)
    else:  # centred, standardized log-normal: right-skewed shocks
        s = float(rng.uniform(0.3, 0.8))
        e = rng.lognormal(0.0, s, n)
        e = (e - np.exp(s * s / 2)) / np.sqrt((np.exp(s * s) - 1) * np.exp(s * s))
        e *= rng.choice((-1.0, 1.0))
        info["sigma_log"] = s
    return e, info


def seasonal_ar(x: np.ndarray, coefs: np.ndarray, s: int) -> np.ndarray:
    """y_t = x_t + sum_j coefs[j] * y_{t-(j+1)s}, computed one cycle at a time."""
    y = x.copy()
    n = len(y)
    for start in range(s, n, s):
        stop = min(start + s, n)
        for j, c in enumerate(coefs, 1):
            lo = start - j * s
            if lo < 0:
                break
            y[start:stop] += c * y[lo : lo + stop - start]
    return y


def seasonal_ma(e: np.ndarray, coefs: np.ndarray, s: int) -> np.ndarray:
    """u_t = e_t + sum_j coefs[j] * e_{t-(j+1)s}."""
    u = e.copy()
    for j, c in enumerate(coefs, 1):
        u[j * s :] += c * e[: -j * s]
    return u


def smooth_profile(rng: np.random.Generator, s: int) -> np.ndarray:
    """A unit-std seasonal profile of length s: a few harmonics, sometimes sharpened."""
    t = 2 * np.pi * np.arange(s) / s
    K = int(rng.integers(1, 5))
    prof = sum(rng.normal(0, 1.0 / k) * np.cos(k * t + rng.uniform(0, 2 * np.pi)) for k in range(1, K + 1))
    if rng.random() < 0.3:  # peaky / asymmetric cycles
        prof = np.exp(rng.uniform(0.5, 2.0) * _standardize(prof))
    return _standardize(prof)


def stochastic_season(rng: np.random.Generator, n: int, s: int, D: int, e: np.ndarray) -> tuple[np.ndarray, dict]:
    """Unit-scale seasonal component of period s driven by innovations ``e`` [n]."""
    prof = np.resize(smooth_profile(rng, s), n)
    if D:
        width = max(1, s // int(rng.integers(4, 16)))  # innovations correlated along the cycle
        eps = np.convolve(e, np.ones(width) / np.sqrt(width), mode="same")
        rate = log_uniform(rng, 0.02, 0.3)
        S = prof + seasonal_ar(rate * eps, np.ones(1), s)
        info = {"seasonal_rate": rate, "smooth_width": width}
    else:
        P = int(rng.integers(1, MAX_SEASONAL_LAGS + 1)) if s < 400 else 1
        Phi = pacf_to_ar(rng.uniform(0.3, 0.95, P))
        Theta = pacf_to_ar(rng.uniform(-0.8, 0.8, int(rng.integers(0, 2))))
        amp = log_uniform(rng, 0.05, 0.5)
        S = prof + amp * seasonal_ar(seasonal_ma(e, Theta, s), Phi, s)
        info = {"Phi": Phi.tolist(), "Theta": Theta.tolist(), "seasonal_noise": amp}
    return _standardize(S), info


def sarima(rng: np.random.Generator, n: int, s: int) -> tuple[np.ndarray, dict]:
    """One path of length n with seasonal period s (s >= 2): ARIMA part + stochastic season."""
    p, q = int(rng.integers(0, 3)), int(rng.integers(0, 3))
    d = int(choose(rng, {"0": 0.55, "1": 0.4, "2": 0.05}))
    D = int(choose(rng, {"0": 0.4, "1": 0.6}))  # D = 1: the seasonal pattern drifts
    phi = pacf_to_ar(rng.uniform(-0.85, 0.85, p)) if p else np.zeros(0)
    theta = pacf_to_ar(rng.uniform(-0.8, 0.8, q)) if q else np.zeros(0)
    kind = choose(rng, INNOVATIONS)
    burn = 100
    e, info = innovations(rng, n + burn, kind)
    a = lfilter(np.r_[1.0, theta], np.r_[1.0, -phi], e)[burn:] if (p or q) else e[burn:]
    for _ in range(d):
        a = np.cumsum(a)
    e_season, _ = innovations(rng, n, kind)
    S, sinfo = stochastic_season(rng, n, s, D, e_season)
    g = log_uniform(rng, 0.3, 5.0)
    sd = float(a.std())
    w = (a / sd if sd > 1e-12 else a) + g * S
    info.update(order=(p, d, q), seasonal_order=(D, s), seasonal_strength=g, phi=phi.tolist(),
                theta=theta.tolist(), **sinfo)
    return w, info


def _standardize(x: np.ndarray) -> np.ndarray:
    sd = float(x.std())
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


class SarimaGenerator(Generator):
    family = "sarima"
    version = "0.1.0"

    def _season(self, rng: np.random.Generator, context_length: int, length: int) -> int:
        P, _ = self.period(rng, context_length)
        return int(np.clip(round(P), 2, max(2, length // 2)))

    def _sample(self, rng, length, context_length):
        kind = choose(rng, self.params.get("kinds", KINDS))
        s1 = self._season(rng, context_length, length)
        base, info1 = sarima(rng, length, s1)
        comps, latent = ["sarima"], {"base": info1}
        y = base
        if kind != "single":
            s2 = s1
            for _ in range(10):  # a second, different time scale
                s2 = self._season(rng, context_length, length)
                if abs(s2 - s1) > 0.2 * s1:
                    break
            second, info2 = sarima(rng, length, s2)
            z = _standardize(second)
            if kind == "additive":
                w = log_uniform(rng, 0.2, 1.0) * float(base.std() or 1.0)
                y = base + w * z
                latent["weight"] = w
            else:
                omega = float(rng.uniform(0.1, 0.6))
                level = float(np.abs(base).mean() or 1.0)
                y = (base + level) * (1.0 + omega * np.tanh(z))  # keep the modulated level away from 0
                latent["omega"] = omega
            comps.append(f"sarima_{kind}")
            latent["second"] = info2
        y = y + float(rng.normal(0, 3))
        d, D = info1["order"][1], info1["seasonal_order"][0]
        meta = {
            "kind": f"{kind}_{'drifting' if D else 'stationary'}_season",
            "components": comps,
            "predictability_hint": "hard" if d + D >= 2 else "medium",
            "latent_parameters": latent,
        }
        return y, meta
