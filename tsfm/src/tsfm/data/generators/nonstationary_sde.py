"""G11 — SDEs with time-varying parameters (roadmap §7.4).

G5 switches between a few fixed regimes; here the parameters themselves move through time,
gradually, abruptly or recurrently (our own parameterization of the roadmap item):

    tv_ou     : dx = theta(t) (mu(t) - x) dt + sigma(t) dW
    tv_drift  : dx = drift(t) dt + sigma(t) dW
    tv_jumps  : tv_ou or tv_drift + compound-Poisson jumps with intensity lambda(t)
    random_walk : pure random walk (kept on purpose: persistence / level anchoring)

Each parameter follows a path drawn from {constant, ramp, switch, recurrent, smooth}. One
Euler step per time step (dt = 1); theta stays in (0, 0.5] so the discretisation is stable.
"""

from __future__ import annotations

import numpy as np

from .base import Generator, choose, log_uniform

KINDS = {"tv_ou": 0.35, "tv_drift": 0.25, "tv_jumps": 0.25, "random_walk": 0.15}
PATHS = {"constant": 0.15, "ramp": 0.25, "switch": 0.25, "recurrent": 0.15, "smooth": 0.2}


def param_path(rng: np.random.Generator, n: int, lo: float, hi: float, log: bool = False) -> tuple[np.ndarray, str]:
    """A parameter trajectory in [lo, hi] (log-scale if ``log``)."""
    kind = choose(rng, PATHS)
    a, b = (np.log(lo), np.log(hi)) if log else (lo, hi)
    u0, u1 = rng.uniform(a, b, 2)
    t = np.arange(n) / max(n - 1, 1)
    if kind == "constant":
        p = np.full(n, u0)
    elif kind == "ramp":  # gradual transition
        p = u0 + (u1 - u0) * t
    elif kind == "switch":  # abrupt transition(s)
        k = int(rng.integers(1, 4))
        cuts = np.sort(rng.integers(1, n, k))
        p = np.repeat(rng.uniform(a, b, k + 1), np.diff(np.r_[0, cuts, n]))
    elif kind == "recurrent":  # comes back periodically
        cycles = log_uniform(rng, 0.5, 6.0)
        p = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * np.sin(2 * np.pi * cycles * t + rng.uniform(0, 2 * np.pi))
    else:  # smooth random path
        w = np.cumsum(rng.standard_normal(n))
        w = np.convolve(w, np.ones(max(1, n // 20)) / max(1, n // 20), mode="same")
        w = (w - w.min()) / (np.ptp(w) or 1.0)
        p = a + (b - a) * w
    p = np.clip(p, a, b)
    return (np.exp(p) if log else p), kind


class NonstationarySDEGenerator(Generator):
    family = "nonstationary_sde"
    version = "0.1.0"

    def _sample(self, rng, length, context_length):
        n = length
        kind = choose(rng, self.params.get("kinds", KINDS))
        e = rng.standard_normal(n)
        paths: dict[str, str] = {}
        if kind == "random_walk":
            x = np.cumsum(log_uniform(rng, 0.1, 2.0) * e)
        else:
            sigma, paths["sigma"] = param_path(rng, n, 0.05, 2.0, log=True)
            base = kind if kind != "tv_jumps" else choose(rng, {"tv_ou": 0.5, "tv_drift": 0.5})
            if base == "tv_ou":
                theta, paths["theta"] = param_path(rng, n, 0.002, 0.5, log=True)
                scale = float(np.median(sigma / np.sqrt(2 * theta)))  # stationary std scale
                mu, paths["mu"] = param_path(rng, n, -5 * scale, 5 * scale)
                x = np.empty(n)
                xi = float(mu[0])
                th, m, s, ee = theta.tolist(), mu.tolist(), sigma.tolist(), e.tolist()
                for i in range(n):
                    xi += th[i] * (m[i] - xi) + s[i] * ee[i]
                    x[i] = xi
            else:
                drift, paths["drift"] = param_path(rng, n, -0.2, 0.2)
                x = np.cumsum(drift * float(np.median(sigma)) + sigma * e)
            if kind == "tv_jumps":
                lam, paths["jump_rate"] = param_path(rng, n, 1e-4, 0.05, log=True)
                jumps = (rng.random(n) < lam) * rng.standard_t(3, n) * log_uniform(rng, 2.0, 10.0) * float(np.median(sigma))
                x = x + np.cumsum(jumps)
            paths["base"] = base
        y = float(rng.normal(0, 3)) + x
        meta = {
            "kind": kind,
            "components": [kind],
            "predictability_hint": "hard",
            "latent_parameters": {"paths": paths},
        }
        return y, meta
