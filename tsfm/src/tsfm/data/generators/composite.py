"""G7 — non-linear compositions of other families.

    y_t = T(t) + A(t) S(t) + R(t) + eps_t, then optional transforms

Components are drawn from the *configured* base generators (so holdout
exclusions propagate), standardized, then combined with one of:

- additive        : sum_i w_i c_i
- modulated       : c1 * (1 + a * tanh(c2))            amplitude modulation A(t)S(t)
- heteroscedastic : c1 + softplus(c2) * noise         variance driven by a component
- trend_noise     : c1 + c2 + |c1| * small noise      noise level depends on the level
- time_warp       : c1 evaluated on a monotone warped clock (+ c2)

followed by 0–2 transforms: saturation (tanh), soft-clip, softplus (positive
support), signed power, local clipping (sensor saturation on a window).

Metadata keeps the *dominant* family (first component) and the secondary ones,
so ablations can still attribute results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import lfilter

from ..episode import Support
from .base import Generator, choose, log_uniform

COMBINATIONS = {"additive": 0.3, "modulated": 0.25, "heteroscedastic": 0.15, "trend_noise": 0.1, "time_warp": 0.2}
EXTERNAL_FAMILIES = ("cauker",)
TRANSFORMS = {"saturation": 0.25, "soft_clip": 0.2, "softplus": 0.2, "signed_power": 0.2, "local_clip": 0.15}


def _std(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-9 else 1.0)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


class CompositeGenerator(Generator):
    family = "composite"
    version = "0.1.0"

    def __init__(self, components: dict[str, Generator] | None = None, component_mix: dict[str, float] | None = None, **params: Any) -> None:
        super().__init__(**params)
        if components is None:  # standalone use: default base generators
            from . import REGISTRY

            components = {f: cls() for f, cls in REGISTRY.items() if f != self.family}
        # External priors (CauKer) are separate mixture components: they enter a
        # composite only when component_mix names them, so the baseline composite is unchanged.
        explicit = set(component_mix or ())
        self.components = {f: g for f, g in components.items()
                           if f != self.family and (f not in EXTERNAL_FAMILIES or f in explicit)}
        mix = component_mix or {f: 1.0 for f in self.components}
        mix = {f: w for f, w in mix.items() if f in self.components}
        total = sum(mix.values())
        self.component_mix = {f: w / total for f, w in mix.items()}

    def _component(self, rng, n, ctx) -> tuple[np.ndarray, dict]:
        fam = choose(rng, self.component_mix)
        rec = self.components[fam].sample(rng, n, ctx)
        return _std(rec.values[:, 0]), {"family": fam, "kind": rec.metadata["kind"]}

    def _ets_llt(self, rng, length: int, context_length: int):
        """Structural time series: random-walk / damped local linear trend + optional persistent
        level shifts + seasonal component + optional thermal inertia EMA + noise."""
        n = length
        sig_l = log_uniform(rng, 0.02, 0.25)
        if bool(self.params.get("heavy_tail_ets", False)) and rng.random() < 0.3:
            eps_l = sig_l * (rng.standard_t(df=4.0, size=n) / np.sqrt(2.0))
        else:
            eps_l = sig_l * rng.standard_normal(n)
        u_tr = float(rng.random())
        if u_tr < 0.45:  # damped local linear trend
            phi_b = float(rng.uniform(0.80, 0.98))
            sig_b = sig_l * log_uniform(rng, 0.02, 0.20)
            b = lfilter([1.0], [1.0, -phi_b], sig_b * rng.standard_normal(n))
            level = np.cumsum(b + eps_l)
            trend_kind = "damped_llt"
        elif bool(self.params.get("damped_rw", False)) and u_tr < 0.70:  # near-unit-root damped RW (m4_daily, ett)
            phi_l = float(rng.uniform(0.94, 0.998))
            level = lfilter([1.0], [1.0, -phi_l], eps_l)
            trend_kind = "damped_rw"
        else:
            level = np.cumsum(eps_l)
            trend_kind = "rw_level"

        n_shocks = 0
        if rng.random() < 0.45:  # persistent level shifts
            n_shocks = int(rng.integers(1, 3))
            lvl_std = float(np.std(level)) or 1.0
            for pos in rng.integers(max(1, n // 10), max(2, n - 1), size=n_shocks):
                level[pos:] += float(rng.choice([-1.0, 1.0])) * log_uniform(rng, 0.5, 3.0) * lvl_std

        level = _std(level)
        seasonal_fams = [f for f in ("calendar_seasonal", "cauker", "complex_periodic", "trend_seasonal")
                         if f in self.components]
        if seasonal_fams and rng.random() < 0.75:
            fam = str(rng.choice(seasonal_fams))
            rec = self.components[fam].sample(rng, n, context_length)
            seas = _std(rec.values[:, 0])
            amp = log_uniform(rng, 0.25, 2.5)
            y = level + amp * seas
            comps = [trend_kind, fam]
        else:
            amp, fam = 0.0, "none"
            y = level
            comps = [trend_kind]

        ema_p = float(self.params.get("thermal_ema_prob", 0.0))
        if ema_p > 0.0 and rng.random() < ema_p:
            alpha = float(rng.uniform(0.20, 0.90))
            y = lfilter([1.0 - alpha], [1.0, -alpha], y)

        y, ninfo = self.noise(rng, y, default={"low_noise": 0.5, "mid_noise": 0.35, "high_noise": 0.15})
        y = y + float(rng.normal(0, 2))
        meta = {
            "kind": f"ets_{trend_kind}" + (f"+{fam}" if fam != "none" else ""),
            "support": Support.REAL,
            "components": comps,
            "dominant_family": trend_kind,
            "predictability_hint": "medium" if amp > 0.5 else "hard",
            "latent_parameters": {"trend_kind": trend_kind, "n_shocks": n_shocks, "seas_amp": amp, **ninfo},
        }
        return y, meta

    def _tsmixup(self, rng, length: int, context_length: int):
        """TSMixup (Chronos / Tafsut style): clean convex / linear mixture of 2-4 standardized draws."""
        max_k = int(self.params.get("tsmixup_max_k", 3))
        choices = [2, 2, 3] if max_k <= 3 else [2, 2, 3, 3, 4]
        k = int(rng.choice(choices))
        weights = rng.dirichlet(np.ones(k))
        comps = []
        y = np.zeros(length, dtype=np.float64)
        ema_p = float(self.params.get("thermal_ema_prob", 0.0))
        for w in weights:
            c, info = self._component(rng, length, context_length)
            if ema_p > 0.0 and rng.random() < ema_p * 0.6:
                alpha = float(rng.uniform(0.20, 0.90))
                c = _std(lfilter([1.0 - alpha], [1.0, -alpha], c))
            sign = float(rng.choice([-1.0, 1.0]))
            y += sign * float(w) * c
            comps.append(info)
        y = y + float(rng.normal(0, 2))
        meta = {
            "kind": "tsmixup",
            "support": Support.REAL,
            "components": [c["family"] for c in comps],
            "dominant_family": comps[0]["family"],
            "predictability_hint": "medium",
            "latent_parameters": {"weights": weights.tolist(), "component_details": comps},
        }
        return y, meta

    def _var_channel(self, rng, length: int, context_length: int):
        """Univariate slice from a stable coupled VAR(1..3) + shared seasonal + thermal EMA
        system (captures the cross-variable inertia & multi-lag oscillations that helped Phase B
        on ETT / long-horizon benchmarks, without needing multivariate batching)."""
        dim = int(rng.integers(3, 7))
        order = int(rng.integers(1, 4))
        burn = 64
        total = length + burn
        sparsity = float(rng.uniform(0.4, 1.0))
        mats = []
        for p in range(order):
            M = rng.normal(0.0, 1.0 / np.sqrt(dim * (p + 1)), size=(dim, dim))
            mask = rng.random((dim, dim)) < sparsity
            np.fill_diagonal(mask, True)
            mats.append(M * mask)
        comp = np.zeros((dim * order, dim * order), dtype=np.float64)
        for p, M in enumerate(mats):
            comp[:dim, p * dim : (p + 1) * dim] = M
        if order > 1:
            comp[dim:, : dim * (order - 1)] = np.eye(dim * (order - 1))
        rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
        target_rho = float(rng.uniform(0.60, 0.94))
        if rho > 1e-6:
            scale = target_rho / rho
            mats = [M * (scale ** (p + 1)) for p, M in enumerate(mats)]
        L_cov = rng.normal(0.0, 1.0, size=(dim, dim))
        L_cov = L_cov / (np.linalg.norm(L_cov, axis=1, keepdims=True) + 1e-8)
        eps = (rng.standard_t(df=4.0, size=(total, dim)) / np.sqrt(2.0)) if rng.random() < 0.25 else rng.standard_normal((total, dim))
        innov = eps @ L_cov.T
        ys = np.zeros((total, dim), dtype=np.float64)
        if order == 1:
            A0 = mats[0]
            for t in range(1, total):
                ys[t] = A0 @ ys[t - 1] + innov[t]
        elif order == 2:
            A0, A1 = mats[0], mats[1]
            for t in range(2, total):
                ys[t] = A0 @ ys[t - 1] + A1 @ ys[t - 2] + innov[t]
        else:
            A0, A1, A2 = mats[0], mats[1], mats[2]
            for t in range(3, total):
                ys[t] = A0 @ ys[t - 1] + A1 @ ys[t - 2] + A2 @ ys[t - 3] + innov[t]
        y = _std(np.clip(ys[burn:, 0], -1e4, 1e4))
        comps = ["var_coupled"]
        seasonal_fams = [f for f in ("calendar_seasonal", "cauker", "trend_seasonal") if f in self.components]
        if seasonal_fams and rng.random() < 0.80:
            fam = str(rng.choice(seasonal_fams))
            drv = _std(self.components[fam].sample(rng, length, context_length).values[:, 0])
            if rng.random() < 0.45:
                alpha = float(rng.uniform(0.20, 0.88))
                drv = _std(lfilter([1.0 - alpha], [1.0, -alpha], drv))
            y = y + float(rng.choice([-1.0, 1.0])) * log_uniform(rng, 0.5, 3.0) * drv
            comps.append(fam)
        y = y + 0.05 * rng.standard_normal(length) + float(rng.normal(0, 2))
        meta = {
            "kind": f"var{order}_channel",
            "support": Support.REAL,
            "components": comps,
            "dominant_family": "var_coupled",
            "predictability_hint": "medium",
            "latent_parameters": {"dim": dim, "order": order, "target_rho": target_rho},
        }
        return y, meta

    def _sample(self, rng, length, context_length):
        ets_p = float(self.params.get("ets_llt_prob", 0.0))
        mixup_p = float(self.params.get("tsmixup_prob", 0.0))
        var_p = float(self.params.get("var_channel_prob", 0.0))
        if ets_p > 0.0 or mixup_p > 0.0 or var_p > 0.0:
            u = float(rng.random())
            if u < ets_p:
                return self._ets_llt(rng, length, context_length)
            if u < ets_p + mixup_p:
                return self._tsmixup(rng, length, context_length)
            if u < ets_p + mixup_p + var_p:
                return self._var_channel(rng, length, context_length)
        n = length
        comb = choose(rng, self.params.get("combinations", COMBINATIONS))
        c1, i1 = self._component(rng, n, context_length)
        c2, i2 = self._component(rng, n, context_length)
        comps = [i1, i2]
        p: dict[str, Any] = {"combination": comb}

        if comb == "additive":
            ws = [1.0, float(rng.choice([-1, 1])) * log_uniform(rng, 0.2, 1.5)]
            y = c1 + ws[1] * c2
            if rng.random() < 0.4:
                c3, i3 = self._component(rng, n, context_length)
                w3 = float(rng.choice([-1, 1])) * log_uniform(rng, 0.2, 1.0)
                y, ws = y + w3 * c3, ws + [w3]
                comps.append(i3)
            p["weights"] = ws
        elif comb == "modulated":
            a = float(rng.uniform(0.2, 0.9))
            y = c1 * (1 + a * np.tanh(c2))
            p["depth"] = a
        elif comb == "heteroscedastic":
            g = log_uniform(rng, 0.1, 1.0)
            y = c1 + g * _softplus(c2) * rng.standard_normal(n)
            p["gain"] = g
        elif comb == "trend_noise":
            g = log_uniform(rng, 0.05, 0.5)
            y = c1 + 0.5 * c2 + g * np.abs(c1) * rng.standard_normal(n)
            p["gain"] = g
        else:  # time_warp: monotone clock u(t) = t + amp * sin(...) with du/dt > 0
            amp = float(rng.uniform(0.1, 0.8))
            P = log_uniform(rng, 0.5, 4.0) * context_length
            t = np.arange(n, dtype=float)
            u = t + amp * P / (2 * np.pi) * np.sin(2 * np.pi * t / P + rng.uniform(0, 2 * np.pi))
            u = (u - u.min()) / (u.max() - u.min()) * (n - 1)  # keep within the grid
            y = np.interp(u, t, c1) + 0.3 * c2
            p.update(warp_amplitude=amp, warp_period=P)

        support = Support.REAL
        transforms = []
        for _ in range(int(rng.choice([0, 1, 1, 2]))):
            tr = choose(rng, TRANSFORMS)
            y = _std(y)
            if tr == "saturation":
                g = log_uniform(rng, 0.3, 2.0)
                y = np.tanh(g * y) / g
                transforms.append({"op": tr, "gain": g})
            elif tr == "soft_clip":
                c = float(rng.uniform(0.8, 2.5))
                y = c * np.tanh(y / c)
                transforms.append({"op": tr, "level": c})
            elif tr == "softplus":
                s = log_uniform(rng, 0.5, 3.0)
                y = _softplus(s * y) / s
                support = Support.NONNEGATIVE
                transforms.append({"op": tr, "sharpness": s})
            elif tr == "signed_power":
                e = log_uniform(rng, 0.5, 2.0)
                y = np.sign(y) * np.abs(y) ** e
                transforms.append({"op": tr, "exponent": e})
            else:  # local clipping on one window (sensor saturation), not global
                w = int(n * rng.uniform(0.05, 0.3))
                s = int(rng.integers(0, n - w))
                q = float(rng.uniform(0.6, 0.95))
                hi = float(np.quantile(y[s : s + w], q))
                y = y.copy()
                y[s : s + w] = np.minimum(y[s : s + w], hi)
                transforms.append({"op": tr, "start": s, "width": w, "quantile": q})
            if support == Support.NONNEGATIVE and tr != "softplus":
                support = Support.REAL  # later transforms may break positivity

        # Components already carry their own noise: extra noise only sometimes,
        # otherwise compositions drift toward pure noise.
        ninfo, level = {"noise_regime": "none"}, 0.0
        if support == Support.REAL:
            if rng.random() < 0.3 or self.noise_regimes:
                y, ninfo = self.noise(rng, y, default={"low_noise": 0.6, "mid_noise": 0.4})
            level = float(rng.normal(0, 2))
            y = y + level
        meta = {
            "kind": comb + ("+" + "+".join(t["op"] for t in transforms) if transforms else ""),
            "support": support,
            "components": [c["family"] for c in comps],
            "dominant_family": comps[0]["family"],
            "predictability_hint": "hard" if comb in ("heteroscedastic", "trend_noise") else "medium",
            "latent_parameters": {**p, "component_details": comps, "transforms": transforms, "level": level, **ninfo},
        }
        return y, meta
