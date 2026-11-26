"""G13 — classical statistical forecasting models as generators (roadmap §7.6).

Series simulated from the state-space form of the models a forecaster is expected to
match (our own priors over their parameters):

    local_level   ETS(A,N,N)  l_t = l_{t-1} + alpha e_t,            y_t = l_{t-1} + e_t
    holt          ETS(A,A,N)  + slope b_t = b_{t-1} + beta e_t
    damped        ETS(A,Ad,N) slope damped by phi
    hw_additive   ETS(A,A,A)  + additive season of period m (gamma)
    hw_multiplicative  ETS(M,N,M)-like: positive level, multiplicative season and errors
    local_linear  structural local linear trend (independent level / slope / obs noise)
    seasonal_rw   y_t = y_{t-m} + e_t
    croston       intermittent demand: Bernoulli occurrences, mean-reverting log-normal sizes
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ..episode import Support
from .base import Generator, choose, log_uniform

KINDS = {"local_level": 0.15, "holt": 0.12, "damped": 0.13, "hw_additive": 0.18, "hw_multiplicative": 0.12,
         "local_linear": 0.1, "seasonal_rw": 0.1, "croston": 0.1}


def ets(rng: np.random.Generator, n: int, kind: str, m: int) -> tuple[np.ndarray, dict]:
    e = rng.standard_normal(n).tolist()
    alpha = float(rng.uniform(0.05, 0.6))
    beta = float(rng.uniform(0.001, 0.03)) * alpha  # slow slope drift: long horizons stay plausible
    gamma = float(rng.uniform(0.01, 0.3)) * (1 - alpha)
    phi = float(rng.uniform(0.8, 0.98))
    l, b = 0.0, float(rng.normal(0, 0.05))
    season = (rng.standard_normal(m) * log_uniform(rng, 0.5, 4.0)).tolist() if m else []
    damp = kind == "damped"
    has_slope = kind in ("holt", "damped", "hw_additive")
    y = np.empty(n)
    for t in range(n):
        s = season[t % m] if kind == "hw_additive" else 0.0
        bb = phi * b if damp else b
        y[t] = l + (bb if has_slope else 0.0) + s + e[t]
        l = l + (bb if has_slope else 0.0) + alpha * e[t]
        if has_slope:
            b = bb + beta * e[t]
        if kind == "hw_additive":
            season[t % m] = s + gamma * e[t]
    return y, {"alpha": alpha, "beta": beta if has_slope else 0.0, "gamma": gamma if m else 0.0,
               "phi": phi if damp else 1.0}


def hw_multiplicative(rng: np.random.Generator, n: int, m: int) -> tuple[np.ndarray, dict]:
    sigma = log_uniform(rng, 0.01, 0.15)
    e = (sigma * rng.standard_normal(n)).tolist()
    alpha, gamma = float(rng.uniform(0.05, 0.5)), float(rng.uniform(0.01, 0.2))
    l = 10.0
    raw = np.exp(rng.standard_normal(m) * log_uniform(rng, 0.05, 0.5))
    season = (raw / raw.mean()).tolist()
    y = np.empty(n)
    for t in range(n):
        s = season[t % m]
        y[t] = l * s * (1 + e[t])
        l = l * (1 + alpha * e[t])
        season[t % m] = s * (1 + gamma * e[t])
    return y, {"alpha": alpha, "gamma": gamma, "sigma": sigma}


def croston(rng: np.random.Generator, n: int) -> tuple[np.ndarray, dict]:
    """Intermittent demand: Bernoulli occurrences, log-normal sizes around a mean that drifts
    slowly and reverts (a free SES-smoothed level is a geometric random walk and explodes on
    long series)."""
    # demand probability >= 0.2: with rarer demands a history may hold one spike among zeros, its std
    # collapses and the normalized future reaches |z| ~ 1e4 (seen in the generator audit)
    p = float(rng.uniform(0.2, 0.7))
    size = float(log_uniform(rng, 1.0, 50.0))
    tau = log_uniform(rng, 20.0, 500.0)
    a = np.exp(-1.0 / tau)
    drift = lfilter([1.0], [1.0, -a], rng.standard_normal(n) * 0.3 * np.sqrt(1 - a * a))
    sizes = size * np.exp(drift + rng.normal(0, log_uniform(rng, 0.1, 0.6), n))
    y = np.where(rng.random(n) < p, np.maximum(1.0, np.round(sizes)), 0.0)
    return y, {"p_demand": p, "mean_size": size, "size_drift_tau": tau}


class StatisticalGenerator(Generator):
    family = "statistical"
    version = "0.1.0"

    def _sample(self, rng, length, context_length):
        n = length
        kind = choose(rng, self.params.get("kinds", KINDS))
        P, _ = self.period(rng, context_length)
        m = int(np.clip(round(P), 2, max(2, n // 3)))
        support = Support.REAL
        if kind in ("local_level", "holt", "damped", "hw_additive"):
            y, info = ets(rng, n, kind, m if kind == "hw_additive" else 0)
        elif kind == "hw_multiplicative":
            y, info = hw_multiplicative(rng, n, m)
            support = Support.NONNEGATIVE
        elif kind == "local_linear":
            s_l, s_b, s_e = log_uniform(rng, 0.01, 1.0), log_uniform(rng, 1e-4, 0.05), log_uniform(rng, 0.1, 1.0)
            slope = np.cumsum(s_b * rng.standard_normal(n)) + rng.normal(0, 0.05)
            y = np.cumsum(slope + s_l * rng.standard_normal(n)) + s_e * rng.standard_normal(n)
            info = {"sigma_level": s_l, "sigma_slope": s_b, "sigma_obs": s_e}
        elif kind == "seasonal_rw":
            y = rng.standard_normal(n) * log_uniform(rng, 0.05, 0.5)
            y[:m] += rng.standard_normal(m) * log_uniform(rng, 1.0, 5.0)
            for start in range(m, n, m):  # y_t = y_{t-m} + e_t, one cycle at a time
                stop = min(start + m, n)
                y[start:stop] += y[start - m : stop - m]
            info = {}
        else:
            y, info = croston(rng, n)
            support = Support.INTEGER
        if support == Support.REAL:
            y = float(rng.normal(0, 3)) + log_uniform(rng, 0.3, 5.0) * y
        info["season"] = m if kind in ("hw_additive", "hw_multiplicative", "seasonal_rw") else 0
        meta = {"kind": kind, "components": [kind], "support": support,
                "predictability_hint": "medium" if kind != "croston" else "hard", "latent_parameters": info}
        return y, meta
