"""CauKer — Gaussian-process kernel composition + structural causal model, adapted to forecasting.

Our implementation of CauKer (Xie et al., arXiv:2508.02879v3, Algorithm 1). The official
repository (github.com/ShifengXIE/CauKer @ ed00670) has no license, so no code is copied; where
the paper leaves a value open, we use the value of the official ``CauKer.py`` (marked [code]).

Per sample:

1. DAG with ``num_nodes`` = 6 nodes [code: ``num_nodes=6``; the paper's Table 5 sweeps 10-50] in
   topological order; node j takes ``U{0..min(j, P_max)}`` parents among earlier nodes, P_max = 3
   [code; paper Table 4]. Nodes without parents are roots.
2. Roots: ``t_r ~ GP(mu_r, kappa_r)``.
   - ``kappa_r``: ``K ~ U{1..K_max}`` kernels, K_max = 7 [code: ``randint(1, 8)``], drawn with
     replacement from the KernelSynth bank (the paper: "the same kernel functions as" Chronos):
     ExpSineSquared with periods {24, 48, 96, 168, 336, 672, 7, 14, 30, 60, 365, 730, 4, 26, 52, 4,
     6, 12, 4, 40, 10} steps (period 4 listed three times, as in the code), DotProduct(sigma_0 in
     {0, 1, 10}), RBF(l in {0.1, 1, 10}), RationalQuadratic(alpha in {0.1, 1, 10}), White(level in
     {0.1, 1}), Constant; folded left to right with random ``+`` / ``*``.
   - ``mu_r = op(m1, m2)``, ``op in {+, *}``, ``m_i`` uniform over {zero, linear ``a u + b``
     (a, b ~ U(-1, 1)) [code], exponential ``a exp(b u)`` (a, b ~ U(0.5, 1.5)) [code], sparse
     anomalies (1-5 spikes of U(-5, 5)) [code]}, on the normalized grid ``u in [0, 1]`` over the
     series, exactly as the code's ``X = linspace(0, 1, L)``.
3. Non-roots: ``t_v = sigma_v(W z + b)``, ``W, b ~ N(0, 1)``, ``z`` the parents, ``sigma_v``
   uniform over {linear ``a x + b`` (a ~ U(0.5, 2), b ~ U(-1, 1)), ReLU, sigmoid, sin, ``x mod c``
   (c ~ U(1, 5)), leaky ReLU (slope ~ U(0.01, 0.3))}.
4. Output: one node drawn uniformly. The code returns all 6 nodes of a DAG as 6 series; drawing
   one uniformly gives the same marginal distribution without correlated batch members.

Forecasting adaptations (each one a parameter, so it can be ablated):

- ``time_unit`` (512): kernels see ``x = t / time_unit``. CauKer generates 512-point series on
  ``linspace(0, 1, 512)``, so periods are in steps and RBF / RQ length-scales in units of 512
  steps; we keep these units for any episode length (48 to ~12,000 points) instead of
  stretching the kernels over the series. Mean functions still use the normalized grid ``u``.
- sampling: exact Cholesky up to ``max_exact_length`` (256) points; beyond, random Fourier
  features of the same covariance evaluated by one inverse FFT (``sample_spectral_fft``; linear /
  white / constant factors exact). CauKer's exact 512-point GPs cost ~0.12 s per series (its
  Table 2), far too slow for online generation.
- ``standardize_parents`` (True): parents are z-scored before ``W z + b``. Raw values reach
  |x| ~ 10-100 (DotProduct sigma_0 = 10, exponential means), which saturates the sigmoid and turns
  ``mod`` into noise; the code does not standardize (False reproduces it).
- ``max_lag`` (0 = off, as in CauKer): optional causal delay per edge, ``U{0..max_lag}`` steps.
- ``output`` ("any" = CauKer, or "non_root" to always observe a node built by the SCM).
- near-constant contexts (about 1 % of raw samples, e.g. a ReLU node negative everywhere) are
  redrawn, up to 10 times (``constant_redraws`` in metadata).

Ablation switches: ``use_mean`` (False = zero mean), ``composition`` (False = K = 1),
``use_scm`` (False = a single root: Mean + KernelSynth), ``activations`` (subset of the bank;
["linear"] removes the nonlinearities).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Generator
from .gaussian_process import Kernel, Terms, sample_exact

PERIODS = (24, 48, 96, 168, 336, 672, 7, 14, 30, 60, 365, 730, 4, 26, 52, 4, 6, 12, 4, 40, 10)
EXTENDED_CALENDAR_PERIODS = (
    4, 6, 7, 10, 12, 14, 24, 26, 30, 48, 52, 60, 96, 144, 168,
    288, 336, 360, 365, 672, 730, 1008, 1440, 2016, 4032,
)
SHORT_CALENDAR_PERIODS = (4, 6, 7, 10, 12, 14, 24, 26, 30, 48, 52, 60)
LONG_CALENDAR_PERIODS = (96, 144, 168, 288, 336, 360, 365, 672, 730, 1008, 1440, 2016, 4032)
MEANS = ("zero", "linear", "exponential", "anomalies")
ACTIVATIONS = ("linear", "relu", "sigmoid", "sin", "mod", "leaky_relu")


def _non_periodic_bank() -> list[tuple[str, Terms]]:
    bank: list[tuple[str, Terms]] = []
    for s0 in (0.0, 1.0, 10.0):  # DotProduct: sigma_0^2 + x x'
        terms: Terms = [[Kernel("linear", {"variance": 1.0, "offset": 0.0})]]
        if s0 > 0:
            terms.append([Kernel("constant", {"variance": s0**2})])
        bank.append((f"dot{s0:g}", terms))
    for ls in (0.1, 1.0, 10.0):
        bank.append((f"rbf{ls:g}", [[Kernel("rbf", {"variance": 1.0, "lengthscale": ls})]]))
    for a in (0.1, 1.0, 10.0):
        bank.append((f"rq{a:g}", [[Kernel("rational_quadratic", {"variance": 1.0, "lengthscale": 1.0, "alpha": a})]]))
    for lvl in (0.1, 1.0):
        bank.append((f"white{lvl:g}", [[Kernel("white", {"variance": lvl})]]))
    bank.append(("const", [[Kernel("constant", {"variance": 1.0})]]))
    return bank


def kernel_bank(time_unit: float) -> list[tuple[str, Terms]]:
    """The KernelSynth bank as (label, sum-of-products terms). Periods in steps."""
    bank: list[tuple[str, Terms]] = []
    for p in PERIODS:
        bank.append((f"periodic{p}", [[Kernel("periodic", {"variance": 1.0, "period": p / time_unit, "lengthscale": 1.0})]]))
    bank.extend(_non_periodic_bank())
    return bank


def extended_kernel_bank(
    rng: np.random.Generator,
    time_unit: float,
    context_length: int,
    base_non_periodic: list[tuple[str, Terms]],
) -> list[tuple[str, Terms]]:
    """Context-aware periodic bank covering long calendar cycles (up to L / 1.05, including
    360, 1008, 1440, 2016, 4032) plus continuous log-uniform periods."""
    max_p = max(6.0, float(context_length) / 1.05)
    valid_cal = [p for p in EXTENDED_CALENDAR_PERIODS if p <= max_p] or [4, 7]
    bank: list[tuple[str, Terms]] = [
        (f"periodic{p}", [[Kernel("periodic", {"variance": 1.0, "period": p / time_unit, "lengthscale": 1.0})]])
        for p in valid_cal
    ]
    # Add continuous log-uniform periods so non-calendar cycles and 1.05-2x visible periods are covered
    for j in range(6):
        p = float(np.exp(rng.uniform(np.log(4.0), np.log(max_p))))
        ls = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        bank.append((f"per_c{j}", [[Kernel("periodic", {"variance": 1.0, "period": p / time_unit, "lengthscale": ls})]]))
    bank.extend(base_non_periodic)
    return bank


def balanced_kernel_bank(
    rng: np.random.Generator,
    time_unit: float,
    context_length: int,
    base_non_periodic: list[tuple[str, Terms]],
) -> list[tuple[str, Terms]]:
    """Two-tier balanced periodic bank: keeps ~50% weight on short/classic periods (4..60,
    preventing dilution of D=7, M=12, H=24 on long contexts) and ~50% on long/high-freq
    calendar periods (96..4032 up to L/1.05) + continuous log-uniform periods."""
    max_p = max(6.0, float(context_length) / 1.05)
    valid_short = [p for p in SHORT_CALENDAR_PERIODS if p <= max_p] or [4, 7]
    valid_long = [p for p in LONG_CALENDAR_PERIODS if p <= max_p]
    bank: list[tuple[str, Terms]] = []
    # Tier 1: 10 draws from short/classic periods (always strong coverage of 7, 12, 24, 48)
    for j in range(10):
        p = valid_short[int(rng.integers(0, len(valid_short)))]
        bank.append((f"per_s{p}_{j}", [[Kernel("periodic", {"variance": 1.0, "period": p / time_unit, "lengthscale": 1.0})]]))
    # Tier 2: 6 long calendar periods (if visible) + 4 continuous log-uniform periods
    n_long = 6 if valid_long else 0
    for j in range(n_long):
        p = valid_long[int(rng.integers(0, len(valid_long)))]
        bank.append((f"per_l{p}_{j}", [[Kernel("periodic", {"variance": 1.0, "period": p / time_unit, "lengthscale": 1.0})]]))
    for j in range(10 - n_long):
        p = float(np.exp(rng.uniform(np.log(4.0), np.log(max_p))))
        ls = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        bank.append((f"per_c{j}", [[Kernel("periodic", {"variance": 1.0, "period": p / time_unit, "lengthscale": ls})]]))
    bank.extend(base_non_periodic)
    return bank


def compose(rng: np.random.Generator, bank: list[tuple[str, Terms]], k_max: int) -> tuple[Terms, str]:
    """K ~ U{1..k_max} bank kernels folded left to right with random + / * (expanded terms)."""
    K = int(rng.integers(1, k_max + 1))
    picks = rng.integers(0, len(bank), K)
    label, terms = bank[picks[0]]
    expr = label
    for i in picks[1:]:
        lab, t2 = bank[i]
        if rng.random() < 0.5:
            terms, expr = terms + t2, f"({expr} + {lab})"
        else:
            terms, expr = [a + b for a in terms for b in t2], f"({expr} * {lab})"
    return terms, expr


def sample_spectral_fft(rng: np.random.Generator, terms: Terms, x: np.ndarray, n_features: int,
                        oversample: int = 8) -> np.ndarray:
    """Same estimator as ``gaussian_process.sample_rff`` (random Fourier features of each
    product term; linear / white / constant factors exact), evaluated with one inverse FFT:
    the D frequencies are snapped to the grid 2 pi k / (N dx), N = oversample * next_pow2(T),
    so the phase error is at most pi * T / N <= pi / (2 oversample) at the end of the series.
    O(N log N) instead of the O(T D) basis of ``sample_rff`` (~25x faster at T = 3200)."""
    T = len(x)
    dx = float(x[1] - x[0]) if T > 1 else 1.0
    N = oversample * (1 << max(1, (T - 1).bit_length()))
    y = np.zeros(T)
    spec = np.zeros(N, dtype=np.complex128)
    any_spec = False
    for term in terms:
        var = float(np.prod([f.p["variance"] for f in term if f.kind != "linear"]))
        mult = np.ones(T)
        for f in term:
            if f.kind == "linear":
                mult = mult * np.sqrt(f.p["variance"]) * (x - f.p["offset"])
        if any(f.kind == "white" for f in term):
            y += mult * np.sqrt(var) * rng.standard_normal(T)
            continue
        stat = [f for f in term if f.kind in ("rbf", "matern", "periodic", "rational_quadratic", "constant")]
        if not stat:
            y += mult * rng.standard_normal()
            continue
        omega = sum(f.frequencies(rng, n_features) for f in stat)
        a, b = rng.standard_normal(n_features), rng.standard_normal(n_features)
        c = (a - 1j * b) * np.sqrt(var / n_features) * np.exp(1j * omega * x[0])
        k = np.rint(omega * dx * N / (2 * np.pi)).astype(np.int64) % N
        if np.all(mult == 1.0):
            np.add.at(spec, k, c)
            any_spec = True
        else:  # a linear factor multiplies this term only
            s = np.zeros(N, dtype=np.complex128)
            np.add.at(s, k, c)
            y += mult * (np.fft.ifft(s)[:T] * N).real
    if any_spec:
        y += (np.fft.ifft(spec)[:T] * N).real
    return y


def mean_function(rng: np.random.Generator, u: np.ndarray, kind: str) -> tuple[np.ndarray, dict]:
    """CauKer mean bank on the normalized grid u in [0, 1] (distributions of the official code)."""
    if kind == "zero":
        return np.zeros_like(u), {"kind": kind}
    if kind == "linear":
        a, b = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
        return a * u + b, {"kind": kind, "a": a, "b": b}
    if kind == "exponential":
        a, b = float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.5, 1.5))
        return a * np.exp(b * u), {"kind": kind, "a": a, "b": b}
    n = len(u)  # sparse anomalies: 1-5 spikes of U(-5, 5)
    k = int(rng.integers(1, 6))
    m = np.zeros(n)
    np.add.at(m, rng.integers(0, n, k), rng.uniform(-5, 5, k))
    return m, {"kind": kind, "n_spikes": k}


def activation(rng: np.random.Generator, kind: str):
    if kind == "linear":
        a, b = float(rng.uniform(0.5, 2)), float(rng.uniform(-1, 1))
        return (lambda z: a * z + b), {"kind": kind, "a": a, "b": b}
    if kind == "relu":
        return (lambda z: np.maximum(z, 0.0)), {"kind": kind}
    if kind == "sigmoid":
        return (lambda z: 0.5 * (1.0 + np.tanh(0.5 * z))), {"kind": kind}  # overflow-free sigmoid
    if kind == "sin":
        return np.sin, {"kind": kind}
    if kind == "mod":
        c = float(rng.uniform(1, 5))
        return (lambda z: np.mod(z, c)), {"kind": kind, "c": c}
    s = float(rng.uniform(0.01, 0.3))
    return (lambda z: np.where(z > 0, z, s * z)), {"kind": kind, "slope": s}


def _z(v: np.ndarray) -> np.ndarray:
    s = float(v.std())
    return (v - v.mean()) / s if s > 1e-12 else v - v.mean()


class CauKerGenerator(Generator):
    family = "cauker"
    version = "0.1.0"

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        p = params
        self.time_unit = float(p.get("time_unit", 512))
        self.num_nodes = int(p.get("num_nodes", 6))
        self.p_max = int(p.get("p_max", 3))
        self.k_max = int(p.get("k_max", 7))
        self.max_exact = int(p.get("max_exact_length", 256))
        self.rff = int(p.get("rff_features", 384))
        self.standardize = bool(p.get("standardize_parents", True))
        self.max_lag = int(p.get("max_lag", 0))
        self.output = p.get("output", "any")
        self.use_mean = bool(p.get("use_mean", True))
        self.composition = bool(p.get("composition", True))
        self.use_scm = bool(p.get("use_scm", True))
        self.period_mode = str(p.get("period_mode", "fixed"))
        self.activations = tuple(p.get("activations", ACTIVATIONS))
        if (
            self.output not in ("any", "non_root")
            or not set(self.activations) <= set(ACTIVATIONS)
            or self.period_mode not in ("fixed", "extended", "balanced")
        ):
            raise ValueError("cauker: bad output / activations / period_mode")
        self.bank = kernel_bank(self.time_unit)
        self._non_periodic = _non_periodic_bank()

    def _root(self, rng, x, bank: list[tuple[str, Terms]]) -> tuple[np.ndarray, dict]:
        terms, expr = compose(rng, bank, self.k_max if self.composition else 1)
        if len(x) <= self.max_exact:
            f, info = sample_exact(rng, terms, x)
            info["method"] = "exact"
        else:
            f, info = sample_spectral_fft(rng, terms, x, self.rff), {"method": "rff"}
        info["kernel"] = expr
        if self.use_mean:
            u = np.linspace(0.0, 1.0, len(x))
            k1, k2 = rng.choice(MEANS, 2)
            m1, i1 = mean_function(rng, u, str(k1))
            m2, i2 = mean_function(rng, u, str(k2))
            op = "+" if rng.random() < 0.5 else "*"
            f = f + (m1 + m2 if op == "+" else m1 * m2)
            info["mean"] = {"op": op, "m1": i1, "m2": i2}
        return f, info

    def _sample(self, rng, length, context_length):
        """Forecasting adaptation: redraw (up to 10 times) when the context is near-constant
        (e.g. a ReLU node that is negative everywhere); the number of redraws is logged."""
        for attempt in range(10):
            y, meta = self._draw(rng, length, context_length)
            ctx = y[: min(context_length, length)]
            if ctx.std() > 1e-6 * (1.0 + abs(float(ctx.mean()))):
                break
        meta["latent_parameters"]["constant_redraws"] = attempt
        return y, meta

    def _draw(self, rng, length, context_length: int = 512):
        x = np.arange(length, dtype=float) / self.time_unit
        if self.period_mode == "fixed":
            bank = self.bank
        elif self.period_mode == "extended":
            bank = extended_kernel_bank(rng, self.time_unit, context_length, self._non_periodic)
        else:
            bank = balanced_kernel_bank(rng, self.time_unit, context_length, self._non_periodic)
        V = max(self.num_nodes, 2 if self.output == "non_root" else 1) if self.use_scm else 1
        parents: list[list[int]] = [[]]
        for j in range(1, V):  # official code: U{0..min(j, P_max)} parents among earlier nodes
            k = int(rng.integers(0, min(self.p_max, j) + 1))
            if k == 0 and self.output == "non_root" and j == V - 1 and all(not q for q in parents):
                k = 1  # keep at least one SCM-built node to observe
            parents.append(sorted(int(i) for i in rng.choice(j, k, replace=False)) if k else [])
        nodes: list[np.ndarray] = []
        info: list[dict] = []
        for j in range(V):
            if not parents[j]:
                v, d = self._root(rng, x, bank)
                d["role"] = "root"
            else:
                zs = []
                lags = []
                for u in parents[j]:
                    z = _z(nodes[u]) if self.standardize else nodes[u]
                    lag = int(rng.integers(0, self.max_lag + 1)) if self.max_lag else 0
                    if lag:
                        z = np.r_[np.full(lag, z[0]), z[:-lag]]
                    zs.append(z)
                    lags.append(lag)
                W = rng.standard_normal(len(zs))
                b = float(rng.standard_normal())
                act, ainfo = activation(rng, str(rng.choice(self.activations)))
                v = act(np.tensordot(W, np.stack(zs), axes=1) + b)
                d = {"role": "node", "parents": parents[j], "weights": W.round(3).tolist(), "bias": b,
                     "activation": ainfo, **({"lags": lags} if self.max_lag else {})}
            nodes.append(np.asarray(v, dtype=np.float64))
            info.append(d)
        candidates = [j for j in range(V) if parents[j]] if self.output == "non_root" else list(range(V))
        out = int(rng.choice(candidates))
        y = nodes[out]
        roots = sum(1 for q in parents if not q)
        depth = [0] * V
        for j in range(V):
            depth[j] = 1 + max((depth[u] for u in parents[j]), default=-1)
        kind = "gp_root" if not parents[out] else f"scm:{info[out]['activation']['kind']}"
        return y, {
            "kind": kind,
            "components": sorted({d["activation"]["kind"] for d in info if "activation" in d}) or ["gp"],
            "predictability_hint": "medium",
            "latent_parameters": {"n_nodes": V, "n_roots": roots, "output_node": out, "output_depth": depth[out],
                                  "nodes": info},
        }
