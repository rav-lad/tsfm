"""Multivariate relational generator.

Two levels, as in Timer-M1 / t0:
1. *temporal primitives*: independent univariate sources from the G* families;
2. *relational primitives*: operators that build targets from covariates.

Construction of one record with ``C`` channels:

- ``n_targets`` TARGET channels, the rest are covariates;
- each covariate is KNOWN_FUTURE (calendar / planned event / scheduled promo —
  information genuinely known at the cutoff) or PAST_ONLY (any source);
- a fraction of covariates are *decoys* (R8): no edge to any target;
- every target gets a covariate *strength*: ``null`` (no parent), ``weak`` or
  ``strong``, so each batch mixes useful, weak and useless relations;
- target = own univariate baseline + scaled sum of relational effects + noise.

Relational operators (codes R1–R8):

    R1 signed_mix       a * z_t
    R2 lag              a * z_{t - tau}
    R3 nonlinear        tanh / square / relu / threshold of z_{t - tau}
    R4 shared_driver    covariate = b z + eta, target uses latent z (z unobserved)
    R5 regime_response  a_{r_t} z_{t - tau}, r_t a 2-state Markov chain
    R6 event_effect     known event convolved with a carry-over kernel
    R7 cointegration    z random walk, covariate = z + u, target = beta z + v
    R8 decoy            covariate independent of every target

Targets may also depend on *earlier* targets with a strictly positive lag, so
the graph stays acyclic in computation order. Lags are applied on an
extended series and cropped, so the record has no undefined start.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import lfilter

from .episode import Role, Support, SyntheticRecord
from .generators.base import Generator, choose, log_uniform, sample_period, signed_log_uniform

PAST_ONLY_OPS = {"signed_mix": 0.2, "lag": 0.3, "nonlinear": 0.2, "regime_response": 0.1, "shared_driver": 0.1, "cointegration": 0.1}
KNOWN_FUTURE_OPS = {"event_effect": 0.5, "signed_mix": 0.3, "nonlinear": 0.2}
KNOWN_FUTURE_KINDS = {"calendar": 0.4, "planned_event": 0.35, "scheduled_promotion": 0.25}
STRENGTH = {"null": 0.1, "weak": 0.35, "strong": 0.55}
# ratio var(effects) / var(baseline) per strength
STRENGTH_RATIO = {"weak": (0.1, 0.5), "strong": (1.0, 10.0)}


def _standardize(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-9 else 1.0)


def _shift(z: np.ndarray, tau: int) -> np.ndarray:
    """z_{t - tau} with the first tau values repeated (only inside the cropped buffer)."""
    if tau == 0:
        return z
    return np.r_[np.full(tau, z[0]), z[:-tau]]


def known_future_signal(rng: np.random.Generator, n: int, context_length: int, kind: str) -> tuple[np.ndarray, dict]:
    """Information genuinely known in advance: calendars and plans."""
    t = np.arange(n)
    if kind == "calendar":
        # categorical calendar effect (e.g. day-of-week) encoded numerically,
        # or a smooth annual-like cycle
        if rng.random() < 0.6:
            P = int(rng.choice([7, 12, 24, 52]))
            pattern = rng.normal(0, 1, P)
            return pattern[(t + int(rng.integers(0, P))) % P], {"calendar": "categorical", "period": P}
        P, _ = sample_period(rng, context_length)
        return np.sin(2 * np.pi * t / P + rng.uniform(0, 2 * np.pi)), {"calendar": "smooth", "period": float(P)}
    if kind == "planned_event":
        p = log_uniform(rng, 0.005, 0.05)
        x = np.zeros(n)
        for s in np.flatnonzero(rng.random(n) < p):
            x[s : s + int(rng.integers(1, 8))] = 1.0
        return x, {"event_rate": p}
    if kind == "scheduled_promotion":
        every = int(log_uniform(rng, 14, max(15, context_length // 2)))
        dur = int(rng.integers(1, max(2, every // 3)))
        off = int(rng.integers(0, every))
        return (((t - off) % every) < dur).astype(float), {"every": every, "duration": dur}
    raise ValueError(kind)


DEFAULT_ALL_TARGET_SYSTEMS = {
    "factor_group": 0.35,
    "var_seasonal": 0.25,
    "cointegrated_group": 0.15,
    "null_independent": 0.25,
}


class MultivariateGenerator(Generator):
    family = "multivariate"
    version = "0.2.0"

    def __init__(self, univariate: dict[str, Generator], univariate_mix: dict[str, float], **params: Any) -> None:
        super().__init__(**params)
        self.univariate = univariate
        self.univariate_mix = univariate_mix
        self.min_channels = int(params.get("min_channels", 2))
        self.max_channels = int(params.get("max_channels", 4))
        self.max_targets = int(params.get("max_targets", 2))
        self.p_known_future = float(params.get("known_future_probability", 0.35))
        self.decoy_fraction_range = tuple(params.get("decoy_fraction_range", (0.0, 0.5)))
        self.null_task_probability = float(params.get("minimum_decoy_fraction_of_tasks", 0.15))
        self.max_lag = int(params.get("max_lag", 32))
        self.past_only_ops = params.get("past_only_ops") or PAST_ONLY_OPS
        self.known_future_ops = params.get("known_future_ops") or KNOWN_FUTURE_OPS
        self.known_future_kinds = params.get("known_future_kinds") or KNOWN_FUTURE_KINDS
        self.strength = params.get("strength") or STRENGTH
        self.target_parent_probability = float(params.get("target_parent_probability", 0.2))
        self.all_targets_prob = float(params.get("all_targets_probability", 0.0))
        self.system_mix = params.get("system_mix") or DEFAULT_ALL_TARGET_SYSTEMS

    # --------------------------------------------------------------- pieces
    def _source(self, rng: np.random.Generator, n: int, ctx: int) -> tuple[np.ndarray, dict]:
        fam = choose(rng, self.univariate_mix)
        rec = self.univariate[fam].sample(rng, n, ctx)
        return _standardize(rec.values[:, 0]), {"family": fam, "kind": rec.metadata["kind"]}

    def _stationary_noise(self, rng: np.random.Generator, n: int) -> np.ndarray:
        phi = float(rng.uniform(0.0, 0.9))
        return lfilter([1.0], [1.0, -phi], rng.standard_normal(n)) * np.sqrt(1 - phi**2)

    def _effect(self, rng, op: str, z: np.ndarray, ctx: int) -> tuple[np.ndarray, dict]:
        max_tau = max(0, min(self.max_lag, ctx // 4))
        p: dict[str, Any] = {"op": op}
        if op == "signed_mix":
            a = signed_log_uniform(rng, 0.3, 2.0)
            p["coef"] = a
            return a * z, p
        if op == "lag":
            tau = int(rng.integers(1, max_tau + 1)) if max_tau >= 1 else 0
            a = signed_log_uniform(rng, 0.3, 2.0)
            p.update(coef=a, lag=tau)
            return a * _shift(z, tau), p
        if op == "nonlinear":
            tau = int(rng.integers(0, max_tau + 1))
            f = choose(rng, {"tanh": 0.4, "square": 0.2, "relu": 0.2, "threshold": 0.2})
            zl = _shift(z, tau)
            a = log_uniform(rng, 0.5, 3.0)
            if f == "tanh":
                e = np.tanh(a * zl)
            elif f == "square":
                e = zl**2
            elif f == "relu":
                e = np.maximum(zl - float(rng.normal(0, 0.5)), 0.0)
            else:
                e = (zl > float(rng.normal(0, 0.5))).astype(float)
            sign = float(rng.choice([-1.0, 1.0]))
            p.update(function=f, lag=tau, gain=a, sign=sign)
            return sign * e, p
        if op == "regime_response":
            tau = int(rng.integers(0, max_tau + 1))
            p_stay = float(rng.uniform(0.9, 0.995))
            switches = rng.random(len(z)) > p_stay
            regime = np.cumsum(switches) % 2
            coefs = np.array([signed_log_uniform(rng, 0.2, 2.0), signed_log_uniform(rng, 0.2, 2.0)])
            p.update(lag=tau, p_stay=p_stay, coefs=coefs.tolist(), n_switches=int(switches.sum()))
            return coefs[regime] * _shift(z, tau), p
        if op == "event_effect":
            decay = float(rng.uniform(0.0, 0.9)) if rng.random() < 0.6 else 0.0
            a = signed_log_uniform(rng, 0.5, 3.0)
            e = lfilter([1.0], [1.0, -decay], z) if decay > 0 else z
            p.update(coef=a, carryover_decay=decay)
            return a * e, p
        raise ValueError(op)

    def _stable_var(self, rng: np.random.Generator, length: int, dim: int, order: int) -> np.ndarray:
        """Simulate a stable VAR(order) of dimension ``dim`` with spectral radius in [0.55, 0.93]."""
        burn = 64
        total = length + burn
        # Sparse or dense transition matrices
        mats = []
        sparsity = float(rng.uniform(0.35, 1.0))
        for p in range(order):
            M = rng.normal(0.0, 1.0 / np.sqrt(dim * (p + 1)), size=(dim, dim))
            mask = rng.random((dim, dim)) < sparsity
            np.fill_diagonal(mask, True)
            mats.append(M * mask)
        # Companion matrix spectral radius control
        comp = np.zeros((dim * order, dim * order), dtype=np.float64)
        for p, M in enumerate(mats):
            comp[:dim, p * dim : (p + 1) * dim] = M
        if order > 1:
            comp[dim:, : dim * (order - 1)] = np.eye(dim * (order - 1))
        rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
        target_rho = float(rng.uniform(0.55, 0.93))
        if rho > 1e-6:
            scale = target_rho / rho
            mats = [M * (scale ** (p + 1)) for p, M in enumerate(mats)]
        # Correlated innovations (Gaussian or heavy-tailed Student-t)
        L_cov = rng.normal(0.0, 1.0, size=(dim, dim))
        L_cov = L_cov / (np.linalg.norm(L_cov, axis=1, keepdims=True) + 1e-8)
        if rng.random() < 0.25:
            eps = rng.standard_t(df=4.0, size=(total, dim)) / np.sqrt(2.0)
        else:
            eps = rng.standard_normal((total, dim))
        innov = eps @ L_cov.T
        y = np.zeros((total, dim), dtype=np.float64)
        if order == 1:
            A0 = mats[0]
            for t in range(1, total):
                y[t] = A0 @ y[t - 1] + innov[t]
        elif order == 2:
            A0, A1 = mats[0], mats[1]
            for t in range(2, total):
                y[t] = A0 @ y[t - 1] + A1 @ y[t - 2] + innov[t]
        else:
            A0, A1, A2 = mats[0], mats[1], mats[2]
            for t in range(3, total):
                y[t] = A0 @ y[t - 1] + A1 @ y[t - 2] + A2 @ y[t - 3] + innov[t]
        return np.clip(y[burn:], -1e4, 1e4)

    def _sample_all_targets(self, rng: np.random.Generator, length: int, ctx: int, C: int) -> tuple[np.ndarray, dict]:
        """Simultaneous all-TARGET multivariate group (matching GIFT-Eval multivariate tasks):
        factor_group (shared seasonal/CauKer drivers with lags + thermal EMA smoothing + optional decoys),
        var_seasonal (stable VAR(1..3) + optional shared seasonal factors),
        cointegrated_group (common stochastic trend + stationary/seasonal spreads), or
        null_independent (pure independent channels so GroupAttention learns to ignore decoys)."""
        B = self.max_lag + 1
        n = length + B
        max_tau = max(1, min(self.max_lag, ctx // 4))
        system = choose(rng, self.system_mix)
        roles = [int(Role.TARGET)] * C
        channels: list[np.ndarray] = []
        n_decoys = 0

        if system == "null_independent":
            n_decoys = C
            for _ in range(C):
                x, _ = self._source(rng, n, ctx)
                level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
                channels.append(level + scale * x)
        elif system == "factor_group":
            decoy_frac = float(rng.uniform(*self.decoy_fraction_range))
            n_decoys = int(round(C * decoy_frac))
            n_decoys = min(n_decoys, max(0, C - 2))  # keep >= 2 coupled channels
            n_coupled = C - n_decoys
            k_factors = int(rng.integers(1, min(3, n_coupled) + 1))
            factors = [self._source(rng, n, ctx)[0] for _ in range(k_factors)]
            for _ in range(n_coupled):
                eff = np.zeros(n, dtype=np.float64)
                active = rng.choice(k_factors, size=int(rng.integers(1, k_factors + 1)), replace=False)
                for f_idx in active:
                    z = factors[int(f_idx)]
                    if rng.random() < 0.6:
                        tau = int(rng.integers(0, max_tau + 1))
                        z = _shift(z, tau)
                    if rng.random() < 0.4:  # thermal / inertia EMA smoothing
                        alpha = float(rng.uniform(0.15, 0.92))
                        z = lfilter([1.0 - alpha], [1.0, -alpha], z)
                    if rng.random() < 0.25:  # mild nonlinearity
                        nl = choose(rng, {"tanh": 0.5, "relu": 0.3, "square": 0.2})
                        if nl == "tanh":
                            z = np.tanh(log_uniform(rng, 0.5, 2.5) * z)
                        elif nl == "relu":
                            z = np.maximum(z - float(rng.normal(0, 0.4)), 0.0)
                        else:
                            z = z**2
                    eff += signed_log_uniform(rng, 0.3, 2.0) * _standardize(z)
                base, _ = self._source(rng, n, ctx)
                ratio = log_uniform(rng, 0.35, 12.0)
                y = base + np.sqrt(ratio) * _standardize(eff) + 0.05 * rng.standard_normal(n)
                level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
                channels.append(level + scale * y)
            for _ in range(n_decoys):
                x, _ = self._source(rng, n, ctx)
                level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
                channels.append(level + scale * x)
        elif system == "var_seasonal":
            decoy_frac = float(rng.uniform(0.0, min(0.4, self.decoy_fraction_range[1])))
            n_decoys = min(int(round(C * decoy_frac)), max(0, C - 2))
            n_coupled = C - n_decoys
            order = int(rng.integers(1, 4))
            var_y = self._stable_var(rng, n, n_coupled, order)
            # Optional shared seasonal / smooth driver across coupled channels
            shared_drv = None
            if rng.random() < 0.75:
                pref = [k for k in ("calendar_seasonal", "cauker", "trend_seasonal") if k in self.univariate]
                if pref:
                    fam = pref[int(rng.integers(0, len(pref)))]
                    shared_drv = _standardize(self.univariate[fam].sample(rng, n, ctx).values[:, 0])
                else:
                    shared_drv = self._source(rng, n, ctx)[0]
            for j in range(n_coupled):
                y = _standardize(var_y[:, j])
                if shared_drv is not None:
                    tau = int(rng.integers(0, max_tau + 1)) if rng.random() < 0.5 else 0
                    drv = _shift(shared_drv, tau)
                    if rng.random() < 0.35:
                        alpha = float(rng.uniform(0.2, 0.88))
                        drv = lfilter([1.0 - alpha], [1.0, -alpha], drv)
                    w_s = signed_log_uniform(rng, 0.4, 3.0)
                    y = y + w_s * _standardize(drv)
                y = y + 0.05 * rng.standard_normal(n)
                level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
                channels.append(level + scale * y)
            for _ in range(n_decoys):
                x, _ = self._source(rng, n, ctx)
                level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
                channels.append(level + scale * x)
        elif system == "cointegrated_group":
            decoy_frac = float(rng.uniform(*self.decoy_fraction_range))
            n_decoys = min(int(round(C * decoy_frac)), max(0, C - 2))
            n_coupled = C - n_decoys
            n_trends = 1 if (n_coupled <= 3 or rng.random() < 0.7) else 2
            trends = [np.cumsum(rng.standard_normal(n)) * 0.1 for _ in range(n_trends)]
            shared_seas = self._source(rng, n, ctx)[0] if rng.random() < 0.5 else None
            for _ in range(n_coupled):
                tr = sum(signed_log_uniform(rng, 0.4, 2.0) * trends[k] for k in range(n_trends))
                spread = 0.15 * self._stationary_noise(rng, n)
                y = tr + spread
                if shared_seas is not None:
                    y = y + signed_log_uniform(rng, 0.1, 0.6) * _shift(shared_seas, int(rng.integers(0, max_tau + 1)))
                level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
                channels.append(level + scale * y)
            for _ in range(n_decoys):
                x, _ = self._source(rng, n, ctx)
                level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
                channels.append(level + scale * x)
        else:
            raise ValueError(f"unknown multivariate system {system!r}")

        perm = rng.permutation(C)
        values = np.stack([channels[o] for o in perm], axis=1)[B:]
        meta = {
            "kind": f"C{C}:T{C}:sys={system}",
            "support": Support.REAL,
            "roles": roles,
            "components": [system],
            "predictability_hint": "medium",
            "latent_parameters": {
                "system": system,
                "null_task": system == "null_independent",
                "n_decoys": n_decoys,
                "decoy_fraction": float(n_decoys) / C,
            },
        }
        return values, meta

    # --------------------------------------------------------------- main
    def _sample(self, rng, length, context_length):
        ctx = context_length
        C = int(rng.integers(self.min_channels, self.max_channels + 1))
        if self.all_targets_prob > 0.0 and rng.random() < self.all_targets_prob:
            return self._sample_all_targets(rng, length, ctx, C)
        B = self.max_lag + 1
        n = length + B
        n_t = int(rng.integers(1, min(self.max_targets, C - 1) + 1))
        n_cov = C - n_t

        # ---------------- covariates
        null_task = rng.random() < self.null_task_probability
        decoy_frac = 1.0 if null_task else float(rng.uniform(*self.decoy_fraction_range))
        decoys = rng.random(n_cov) < decoy_frac
        if not null_task and decoys.all():  # outside null tasks, keep >= 1 useful covariate
            decoys[int(rng.integers(0, n_cov))] = False
        covs: list[dict[str, Any]] = []
        for j in range(n_cov):
            is_kf = rng.random() < self.p_known_future
            info: dict[str, Any] = {"role": int(Role.KNOWN_FUTURE if is_kf else Role.PAST_ONLY), "decoy": bool(decoys[j])}
            if is_kf:
                kind = choose(rng, self.known_future_kinds)
                x, kinfo = known_future_signal(rng, n, ctx, kind)
                info.update(construction="known_future", kind=kind, **kinfo)
            else:
                construction = "independent"
                if not info["decoy"]:
                    # the operator is decided here because R4/R7 shape the covariate itself
                    planned = choose(rng, self.past_only_ops)
                    info["planned_op"] = planned
                    if planned in ("shared_driver", "cointegration"):
                        construction = planned
                if construction == "shared_driver":
                    zl, sinfo = self._source(rng, n, ctx)
                    b = signed_log_uniform(rng, 0.5, 2.0)
                    x = b * zl + log_uniform(rng, 0.1, 1.0) * rng.standard_normal(n)
                    info.update(latent=zl, loading=b, **{f"latent_{k}": v for k, v in sinfo.items()})
                elif construction == "cointegration":
                    zl = np.cumsum(rng.standard_normal(n)) * 0.1
                    x = zl + 0.1 * self._stationary_noise(rng, n)
                    info.update(latent=zl)
                else:
                    x, sinfo = self._source(rng, n, ctx)
                    info.update(**{f"source_{k}": v for k, v in sinfo.items()})
                info["construction"] = construction
            info["values"] = x
            covs.append(info)

        # ---------------- targets
        targets: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        useful = [j for j, c in enumerate(covs) if not c["decoy"]]
        for i in range(n_t):
            strength = "null" if (null_task or not useful) else choose(rng, self.strength)
            parents: list[tuple[str, int]] = []
            if strength != "null":
                k = int(rng.integers(1, min(3, len(useful)) + 1))
                parents = [("cov", int(j)) for j in rng.choice(useful, size=k, replace=False)]
                if i > 0 and rng.random() < self.target_parent_probability:
                    parents.append(("target", int(rng.integers(0, i))))
            effects = np.zeros(n)
            coint_beta = None
            for kind, j in parents:
                if kind == "target":
                    tau = int(rng.integers(1, max(2, min(self.max_lag, ctx // 4)) + 1))
                    a = signed_log_uniform(rng, 0.3, 1.5)
                    e = a * _shift(targets[j]["values"], tau)
                    p = {"op": "lag", "coef": a, "lag": tau}
                else:
                    c = covs[j]
                    if c["construction"] == "shared_driver":
                        e, p = c["latent"], {"op": "shared_driver", "loading": c["loading"]}
                    elif c["construction"] == "cointegration":
                        coint_beta = signed_log_uniform(rng, 0.5, 2.0)
                        e, p = coint_beta * c["latent"], {"op": "cointegration", "beta": coint_beta}
                    elif c["role"] == Role.KNOWN_FUTURE:
                        e, p = self._effect(rng, choose(rng, self.known_future_ops), c["values"], ctx)
                    else:
                        e, p = self._effect(rng, c["planned_op"], c["values"], ctx)
                effects += e
                edges.append({"parent_kind": kind, "parent": j, "child_target": i, **p})

            if coint_beta is not None:  # baseline must be stationary for cointegration
                base, binfo = self._stationary_noise(rng, n), {"family": "stationary_ar1", "kind": "coint_residual"}
            else:
                base, binfo = self._source(rng, n, ctx)
            ratio = 0.0
            if strength != "null" and np.std(effects) > 1e-9:
                ratio = log_uniform(rng, *STRENGTH_RATIO[strength])
                if coint_beta is not None:
                    y = effects + np.sqrt(1.0 / ratio) * 0.1 * base  # keep the common trend dominant
                else:
                    y = base + np.sqrt(ratio) * _standardize(effects)
            else:
                strength = "null" if strength != "null" and np.std(effects) <= 1e-9 else strength
                y = base
            y = y + 0.05 * rng.standard_normal(n)
            level, scale = float(rng.normal(0, 3)), log_uniform(rng, 0.1, 10.0)
            targets.append({"values": level + scale * y, "strength": strength, "effect_ratio": ratio,
                            "baseline": binfo, "parents": [list(p) for p in parents]})

        # ---------------- assemble, crop the lag buffer, shuffle channels
        channels = [t["values"] for t in targets] + [c["values"] for c in covs]
        roles = [int(Role.TARGET)] * n_t + [c["role"] for c in covs]
        perm = rng.permutation(C)  # perm[new] = old
        inv = np.argsort(perm)  # inv[old] = new
        values = np.stack([channels[o] for o in perm], axis=1)[B:]
        roles = [roles[o] for o in perm]

        def new_index(kind: str, j: int) -> int:
            return int(inv[j if kind == "target" else n_t + j])

        graph_edges = [
            {**{k: v for k, v in e.items() if k not in ("parent", "child_target", "parent_kind")},
             "parent": new_index(e["parent_kind"], e["parent"]), "child": new_index("target", e["child_target"])}
            for e in edges
        ]
        nodes = []
        for old in range(C):
            if old < n_t:
                t = targets[old]
                nodes.append({"role": "TARGET", "strength": t["strength"], "effect_ratio": t["effect_ratio"], "baseline": t["baseline"]})
            else:
                c = covs[old - n_t]
                nodes.append({
                    "role": Role(c["role"]).name, "decoy": c["decoy"], "construction": c["construction"],
                    **{k: v for k, v in c.items() if k not in ("values", "latent", "role", "decoy", "construction")},
                })
        nodes = [nodes[o] | {"index": new} for new, o in enumerate(perm)]
        strengths = sorted({t["strength"] for t in targets})
        meta = {
            "kind": f"C{C}:T{n_t}:KF{sum(r == Role.KNOWN_FUTURE for r in roles)}:" + "/".join(strengths),
            "support": Support.REAL,
            "roles": roles,
            "components": sorted({e["op"] for e in graph_edges}) or ["independent"],
            "predictability_hint": "medium",
            "latent_parameters": {"null_task": bool(null_task), "decoy_fraction": decoy_frac},
            "graph": {"nodes": nodes, "edges": graph_edges},
        }
        return values, meta
