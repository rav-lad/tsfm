"""G10 — temporal causal graphs of latent processes (roadmap §7.3).

Our own parameterization of the "CauKer / causal generator" idea (TempoPFN, TimeH2O): a
random DAG of K hidden processes over time, observed through one sink node.

    roots      : AR(1), random walk, sinusoid (random period), trend, regime steps
    other node : x_k(t) = a_k x_k(t-1) + sum_j w_kj(t) * f_kj(x_j(t - lag_kj)) + s_k e_k(t)
                 f in {identity, tanh, relu, sin, square-sign}, lag in [0, 0.1 L],
                 w_kj(t) constant or slowly varying (time-dependent coefficients)
    output     : the sink node (topologically last), sometimes plus a small multiplicative
                 interaction of two nodes

Every node is standardized after it is built, so deep chains neither explode nor vanish;
the self-loop a_k < 1 keeps each node stable.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .base import Generator, choose, log_uniform

ROOTS = {"ar1": 0.25, "random_walk": 0.25, "sinusoid": 0.25, "trend": 0.1, "steps": 0.15}
LINKS = {"identity": 0.3, "tanh": 0.25, "relu": 0.15, "sin": 0.15, "sign_square": 0.15}


def _std(x: np.ndarray) -> np.ndarray:
    s = float(x.std())
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


def _root(rng: np.random.Generator, n: int, kind: str, context_length: int) -> np.ndarray:
    t = np.arange(n)
    if kind == "ar1":
        phi = rng.uniform(0.3, 0.98)
        return lfilter([1.0], [1.0, -phi], rng.standard_normal(n))
    if kind == "random_walk":
        return np.cumsum(rng.standard_normal(n))
    if kind == "sinusoid":
        period = log_uniform(rng, 4.0, max(6.0, 0.7 * context_length))
        return np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
    if kind == "trend":
        return (t / n) ** rng.uniform(0.5, 2.0) * rng.choice((-1.0, 1.0))
    k = int(rng.integers(1, 6))  # steps: piecewise-constant regimes
    cuts = np.sort(rng.integers(1, n, k))
    return np.repeat(rng.standard_normal(k + 1), np.diff(np.r_[0, cuts, n]))


def _link(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "identity":
        return x
    if kind == "tanh":
        return np.tanh(1.5 * x)
    if kind == "relu":
        return np.maximum(x, 0.0)
    if kind == "sin":
        return np.sin(2.0 * x)
    return np.sign(x) * x * x


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    return np.r_[np.full(lag, x[0]), x[: len(x) - lag]] if lag else x


class CausalGenerator(Generator):
    family = "causal"
    version = "0.1.0"

    def _sample(self, rng, length, context_length):
        n = length
        K = int(rng.integers(3, 7))
        n_roots = int(rng.integers(1, max(2, K - 1)))
        nodes, desc = [], []
        for k in range(K):
            if k < n_roots:
                kind = choose(rng, ROOTS)
                nodes.append(_std(_root(rng, n, kind, context_length)))
                desc.append({"node": k, "root": kind})
                continue
            n_par = int(rng.integers(1, min(3, k) + 1))
            parents = rng.choice(k, n_par, replace=False)
            drive = np.zeros(n)
            edges = []
            for j in parents:
                link = choose(rng, LINKS)
                lag = int(rng.integers(0, max(1, int(0.1 * context_length)) + 1))
                w = rng.normal(0, 1)
                if rng.random() < 0.3:  # time-varying coefficient
                    w = w * (1 + 0.8 * np.sin(2 * np.pi * np.arange(n) / log_uniform(rng, 0.5 * n, 4 * n)
                                              + rng.uniform(0, 2 * np.pi)))
                drive = drive + w * _link(_lagged(nodes[j], lag), link)
                edges.append({"parent": int(j), "link": link, "lag": lag})
            a = rng.uniform(0.0, 0.95)
            noise = log_uniform(rng, 0.02, 0.5) * rng.standard_normal(n)
            u = drive + noise
            x = lfilter([1.0], [1.0, -a], u)  # self-loop: persistence of the node
            nodes.append(_std(x))
            desc.append({"node": k, "self_loop": a, "edges": edges})
        y = nodes[-1]
        interaction = rng.random() < 0.2
        if interaction:
            i, j = rng.choice(K, 2, replace=False)
            y = y + rng.uniform(0.1, 0.5) * nodes[i] * nodes[j]
        y = float(rng.normal(0, 3)) + log_uniform(rng, 0.3, 5.0) * y
        meta = {
            "kind": f"dag{K}_{desc[-1].get('root', 'sink')}",
            "components": [d.get("root", "node") for d in desc],
            "predictability_hint": "medium",
            "latent_parameters": {"n_nodes": K, "n_roots": n_roots, "nodes": desc, "interaction": interaction},
        }
        return y, meta
